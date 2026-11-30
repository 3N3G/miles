"""Submit frozen toy trials, record each job immediately, and start its observer."""

import argparse
import datetime
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_job_state import record
from experiments.tcs_async_rl.toy_prepare_run import finalize

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path('/home/ubuntu/.cache/miles/tcs-async-rl/runs')
WORK = Path('/work1/aviralkumar/geney/tcs-async-rl')


def remote(argv, *, timeout=60):
    return subprocess.run(['ssh', 'amd', shlex.join(argv)], capture_output=True, text=True,
                          timeout=timeout, check=True).stdout


def reserved_gpus(session_uuid):
    jobs = {}
    for path in RUNS.glob('toy-*/submission.json'):
        value = json.loads(path.read_text())
        if value.get('session_uuid') == session_uuid and value.get('job_id'):
            config = path.parent / 'approved-config.json'
            gpus = json.loads(config.read_text())['allocation']['physical_gpus'] if config.exists() else value['physical_gpus']
            jobs[value['job_id']] = gpus
    if not jobs:
        return 0
    # Query the live controller, because accounting can lag a fresh submission.
    output = remote(['squeue', '-u', 'geney', '--noheader', '--format=%i|%T'])
    return sum(jobs[parts[0]] for line in output.splitlines() if (parts := line.split('|'))[0] in jobs)


def reserved_budget_seconds(authorization_file):
    jobs = {}
    for path in RUNS.glob('toy-*/submission.json'):
        submission = json.loads(path.read_text())
        if not submission.get('job_id'):
            continue
        config_path = path.parent/'approved-config.json'
        if not config_path.exists():
            continue
        config = json.loads(config_path.read_text())
        if config.get('authorization_file') == authorization_file:
            jobs[str(submission['job_id'])] = (submission['walltime_seconds'], config['allocation']['physical_gpus'])
    if not jobs:
        return 0
    output = remote(['sacct','-X','--noheader','--parsable2','--jobs',','.join(jobs),
                     '--format=JobIDRaw,State,ElapsedRaw'])
    terminal = {'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED'}
    elapsed = {}
    for line in output.splitlines():
        job, state, seconds = line.split('|')
        if job in jobs and state.split()[0] in terminal:
            elapsed[job] = int(seconds)
    return sum(elapsed.get(job, seconds)*gpus for job,(seconds,gpus) in jobs.items())


def submit(name, *, arm, seconds, dependency):
    if not re.fullmatch(r'toy-[a-z0-9-]+', name):
        raise ValueError('Use a declared toy trial name')
    config=json.loads((RUNS/name/'approved-config.json').read_text())
    authorization_file = config['authorization_file']
    if Path(authorization_file).name != authorization_file:
        raise ValueError('Authorization must name one repository file')
    authorization = json.loads((ROOT/'experiments/tcs_async_rl'/authorization_file).read_text())
    from experiments.tcs_async_rl.toy_inference_profiles import verify_stochastic_ready

    verify_stochastic_ready(config, RUNS)
    remaining = (datetime.datetime.fromisoformat(authorization['deadline_utc'])
                 - datetime.datetime.now(datetime.UTC)).total_seconds()
    if (seconds > remaining or reserved_gpus(authorization['agent_session_uuid'])
            + config['allocation']['physical_gpus'] > authorization['maximum_simultaneous_gpus']):
        raise RuntimeError('Trial exceeds the remaining wall-clock window or reserved GPU cap')
    if authorization.get('maximum_reserved_gpu_seconds') is not None and (
            reserved_budget_seconds(authorization_file)+seconds*config['allocation']['physical_gpus']
            > authorization['maximum_reserved_gpu_seconds']):
        raise RuntimeError('Trial exceeds its frozen worst-case inference allocation budget')
    directory = RUNS/name
    if (directory/'submission.json').exists() and json.loads((directory/'submission.json').read_text()).get('job_id'):
        raise ValueError('Trial was already submitted')
    finalize(SimpleNamespace(name=name,run_dir=directory,work_dir=WORK,arm=arm,seconds=seconds))
    submission = json.loads((directory/'submission.json').read_text())
    checkout, target = Path(submission['checkout']), Path(submission['remote_run'])
    remote(['git','-C','/work1/aviralkumar/geney/miles-ian','pull','--rebase'])
    remote(['git','-C','/work1/aviralkumar/geney/miles-ian','worktree','add','--quiet','--detach',
            str(checkout),submission['source_commit']])
    remote(['mkdir',str(target)])
    subprocess.run(['rsync','-a',str(directory)+'/',f'amd:{target}/'],check=True,timeout=60)
    command = ['sbatch','--parsable',f"--comment=toy:{name}:{authorization['agent_session_uuid']}"]
    if dependency:
        if not re.fullmatch(r'afterok:\d+(?::\d+)*',dependency):
            raise ValueError('Only recorded successful-parent dependencies are supported')
        command.append('--dependency='+dependency)
    output = remote([*command,str(target/'job.py')])
    job = re.fullmatch(r'(\d+)(?:;[^\s]+)?\s*',output)
    if job is None:
        (directory/'submission-output.txt').write_text(output)
        raise RuntimeError('Submission did not return one numeric Slurm job ID')
    submission.update(job_id=job[1],submitted_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),
                      dependency=dependency,authorization_file=authorization_file)
    write_json(directory/'submission.json',submission)
    record(ROOT,{'job_id':job[1],'status':'SUBMITTED','run':name,'source_commit':submission['source_commit'],
                 'physical_gpus':config['allocation']['physical_gpus'],'walltime_seconds':seconds,
                 'seed':config['seed'],'benchmark':config['benchmark'],'arm':arm,'dependency':dependency},
           summary=f'Submitted planned toy trial{name} as{job[1]} within the eight-GPU window',
           next_action='Supervise native progress, evaluation accuracy, entropy, divergence and terminal publication.')
    log=(directory/'observer.log').open('a')
    child=subprocess.Popen([sys.executable,'-m','experiments.tcs_async_rl.gsm8k_watch','--directory',str(directory),
                            '--interval','30'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    log.close()
    write_json(directory/'observer-launch.json',{'pid':child.pid,'session_uuid':authorization['agent_session_uuid']})
    print(json.dumps({'trial':name,'job_id':job[1],'observer_pid':child.pid}),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--arm',choices=('reference','cispo'),required=True)
    parser.add_argument('--seconds',type=int,default=1800)
    parser.add_argument('--dependency',default='afterok:574147')
    args=parser.parse_args()
    submit(args.name,arm=args.arm,seconds=args.seconds,dependency=args.dependency)
