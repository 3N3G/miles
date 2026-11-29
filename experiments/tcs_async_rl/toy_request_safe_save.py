"""Request our own live jobs' safe save when their finalization reserve begins."""

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_job_state import record

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path('/home/ubuntu/.cache/miles/tcs-async-rl/runs')


def request(name, reserve):
    directory = RUNS/name
    submission = json.loads((directory/'submission.json').read_text())
    auth = json.loads((ROOT/'experiments/tcs_async_rl/toy_exploration_20261129.authorization.json').read_text())
    if submission['session_uuid'] != auth['agent_session_uuid']:
        raise ValueError('This session does not own the job')
    source = '''import datetime,json,re,subprocess
from pathlib import Path
from zoneinfo import ZoneInfo
job=JOB
info=subprocess.check_output(['scontrol','show','job',job,'-o'],text=True)
field=lambda name: re.search(r'(?:^|\\s)'+name+r'=(\\S+)',info)[1]
if field('Comment') != COMMENT: raise ValueError('Live scheduler ownership differs')
state=field('JobState')
now=datetime.datetime.now(datetime.timezone.utc)
result={'job_id':job,'run':NAME,'checked_at_utc':now.isoformat(),'state':state,'requested':False}
if state == 'RUNNING':
 end=datetime.datetime.fromisoformat(field('EndTime')).replace(tzinfo=ZoneInfo('America/Chicago'))
 remaining=(end-now).total_seconds()
 result['remaining_seconds']=remaining
 root=Path(REMOTE_RUN)
 marker=root/'early-finalization-request.json'
 if remaining <= RESERVE and not marker.exists() and not (root/'training-finished.json').exists():
  result.update(requested=True,reserve_seconds=RESERVE,reason='Measured5-8minute final evaluation exceeds original5minute reserve.')
  marker.write_text(json.dumps(result,indent=2)+'\\n')
  (root/'checkpoint-request').touch()
print(json.dumps(result))
'''
    values = {'JOB': submission['job_id'], 'COMMENT': f"toy:{name}:{auth['agent_session_uuid']}",
              'NAME': name, 'REMOTE_RUN': submission['remote_run'], 'RESERVE': reserve}
    for key, value in values.items():
        source = source.replace(key, repr(value))
    result = json.loads(subprocess.check_output(['ssh', 'amd', 'python3 -c '+shlex.quote(source)],
                                                text=True, timeout=60))
    if result['requested']:
        write_json(directory/'early-finalization-request.json', result)
        evidence = Path('experiments/tcs_async_rl/evidence/toy_trials')/f'{name}-early-finalization.json'
        write_json(ROOT/evidence, result)
        subprocess.run(['git','add',str(evidence)],cwd=ROOT,check=True)
        subprocess.run(['git','commit','--only','-m',f'Request safe final checkpoint for{result["job_id"]}',
                        '--',str(evidence)],cwd=ROOT,check=True)
        record(ROOT, {'job_id': result['job_id'], 'run': name, 'status': result['state'],
                      'event': 'safe_finalization_request', 'evidence': str(evidence)},
               summary=f'Requested safe checkpoint for{result["job_id"]} with measured evaluation time reserved',
               next_action='Watch final checkpoint publication, final evaluation and terminal archive.')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', action='append', required=True)
    parser.add_argument('--reserve',type=int,default=1200)
    args=parser.parse_args()
    if not 300 <= args.reserve <= 1800:
        raise ValueError('Reserve must remain within the recorded repair')
    for name in args.name:
        request(name,args.reserve)
