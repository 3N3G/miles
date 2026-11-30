"""Serialize fixed sampled-comparison submissions and successful finalizations."""

import argparse
import datetime
import json
import time
from pathlib import Path

from experiments.tcs_async_rl.countdown_sampled_prepare import RUNS
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_finalize_inference import finalize
from experiments.tcs_async_rl.toy_submit import remote, reserved_gpus, submit
from experiments.tcs_async_rl.watch_group import ACTIVE, remote_state

ROOT = Path(__file__).resolve().parents[2]


def evict_finalized_duplicates(directory):
    proof = json.loads((directory/'final-publication.json').read_text())
    if not proof['verified']:
        raise ValueError('Retain terminal local copies until immutable readback succeeds')
    manifest = json.loads((directory/'artifact-verification-request.json').read_text())
    removed = {}
    for name in ('audited-raw-examples.json', 'countdown-training.log'):
        path = directory/name
        if path.exists():
            expected = manifest[name]
            if path.stat().st_size != expected['bytes'] or file_sha256(path) != expected['sha256']:
                raise ValueError('Terminal artifact changed after immutable archive verification')
            path.unlink()
            removed[name] = expected
    write_json(directory/'terminal-cache-eviction.json', {'hf': proof, 'evicted': removed,
               'bytes': sum(r['bytes'] for r in removed.values()), 'originals_retained_on_amd': True})


def cleanup_terminal_transients(directory):
    submission = json.loads((directory/'submission.json').read_text())
    config = json.loads((directory/'approved-config.json').read_text())
    if submission['session_uuid'] != '01a1ed24-1032-7731-910b-824f484f5f71':
        raise ValueError('Only clean this session\'s terminal inference transients')
    if remote_state(submission['job_id'])['state'] != 'COMPLETED':
        raise ValueError('Retain transients while any allocation work remains')
    manifest = json.loads((directory/'manifest.json').read_text())
    image = manifest['qualification']['container']['uri'].split('sha256:')[1]+'.sandbox'
    namespace = config['allocation']['jit_cache_namespace']
    if namespace != 'mi3501x-'+directory.name:
        raise ValueError('Refuse to remove shared compiler caches')
    work = Path(submission['work_dir'])
    run = Path(submission['remote_run'])
    if run != work/'runs'/directory.name:
        raise ValueError('Unexpected terminal run path')
    paths = [str(run/'ray'), *(str(work/'cache'/kind/image/namespace) for kind in ('triton', 'torch_inductor'))]
    code = '''import json,os,shutil
from pathlib import Path
paths=PATHS
removed=[]
for value in paths:
 p=Path(value)
 if p.is_symlink():raise ValueError('Refuse symlinked transient roots')
 if not p.exists():continue
 size=sum((Path(root)/name).lstat().st_size for root,dirs,files in os.walk(p) for name in files)
 shutil.rmtree(p)
 removed.append({'path':value,'bytes':size})
print(json.dumps({'removed':removed,'free_bytes':shutil.disk_usage(WORK).free}))
'''.replace('PATHS', repr(paths)).replace('WORK', repr(str(work)))
    result = json.loads(remote(['python3', '-c', code]))
    write_json(directory/'terminal-transient-cleanup.json', result)


def observe(entry):
    directory = RUNS/entry['name']
    final_name = 'reference-finalization.json' if entry.get('reference_probe') else 'toy-inference-finalization.json'
    if (directory/final_name).exists() and (directory/'final-publication.json').exists():
        return True
    submission = directory/'submission.json'
    if not submission.exists() or not json.loads(submission.read_text()).get('job_id'):
        return False
    job = json.loads(submission.read_text())['job_id']
    scheduler = remote_state(job)
    if scheduler['state'] not in ACTIVE and scheduler['state'] != 'UNKNOWN':
        if scheduler['state'] != 'COMPLETED' or scheduler['exit_code'] != '0:0':
            raise RuntimeError(f"Foreground diagnosis required for {entry['name']} job{job}: {scheduler}")
        complete = directory/'monitor-complete.json'
        if complete.exists() and json.loads(complete.read_text())['remaining_trace_files'] == 0:
            if entry.get('reference_probe'):
                from experiments.tcs_async_rl.countdown_reference_finalize import finalize as finalize_reference

                finalize_reference(directory)
            else:
                finalize(directory)
                evict_finalized_duplicates(directory)
            cleanup_terminal_transients(directory)
            return True
    heartbeat = directory/'monitor-heartbeat.json'
    if heartbeat.exists():
        data = json.loads(heartbeat.read_text())
        checked = datetime.datetime.fromisoformat(data['checked_at_utc'])
        if (datetime.datetime.now(datetime.UTC)-checked).total_seconds() > 300:
            raise RuntimeError(f"Observer stale for {entry['name']}")
        if data['phase'] == 'needs_foreground_diagnosis':
            raise RuntimeError(f"Observer needs diagnosis for {entry['name']}: {data.get('last_error_type')}")
    return False


def cycle(manifest):
    if (RUNS/'countdown-sampled-supervisor.pause').exists():
        return False
    data = json.loads(manifest.read_text())
    entries = [*data.get('auxiliary', []), *data['development']]
    complete = {e['name'] for e in entries if observe(e)}
    if len(complete) == len(entries):
        return True
    for entry in sorted(entries, key=lambda e: (e.get('restart', -1), entries.index(e))):
        path = RUNS/entry['name']/'submission.json'
        if path.exists() and json.loads(path.read_text()).get('job_id'):
            continue
        config = json.loads((RUNS/entry['name']/'approved-config.json').read_text())
        auth = json.loads((ROOT/'experiments/tcs_async_rl'/config['authorization_file']).read_text())
        parent_run = entry.get('serial_predecessor_run')
        predecessor = json.loads((RUNS/parent_run/'submission.json').read_text())['job_id'] if parent_run else None
        if not predecessor and reserved_gpus(auth['agent_session_uuid']) >= auth['maximum_simultaneous_gpus']:
            break
        dependency = 'afterok:'+entry['parent']+(':'+predecessor if predecessor else '')
        submit(entry['name'], arm=entry['arm'], seconds=entry.get('walltime_seconds', 3600), dependency=dependency,
               serial_predecessor=predecessor)
    write_json(RUNS/'countdown-sampled-supervisor-heartbeat.json', {
        'checked_at_utc': datetime.datetime.now(datetime.UTC).isoformat(),
        'finalized': sorted(complete), 'planned': len(entries), 'manifest': str(manifest)})
    return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    # Foreground supervision still diagnoses every failure. This process only
    # automates already declared work and stops on any unrecognized state.
    while not cycle(args.manifest):
        time.sleep(30)
