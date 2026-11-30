"""Read scheduler accounting for this session's toy jobs and count physical GPU time."""

import argparse
import datetime
import json
import shlex
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.toy_authorization import (
    COUNTDOWN_SAMPLED_AUTHORIZATIONS, budget_authorizations, load_authorization,
)

ROOT = Path(__file__).parent
RUNS = Path('/home/ubuntu/.cache/miles/tcs-async-rl/runs')


def summarize(rows, captured_at):
    transitions = []
    for row in rows:
        if row['start_utc'] in ('Unknown', 'None', '') or not row['elapsed_seconds']:
            continue
        start = datetime.datetime.fromisoformat(row['start_utc']).replace(tzinfo=datetime.UTC)
        end = (datetime.datetime.fromisoformat(row['end_utc']).replace(tzinfo=datetime.UTC)
               if row['end_utc'] not in ('Unknown', 'None', '') else captured_at)
        transitions.extend(((start, row['physical_gpus']), (end, -row['physical_gpus'])))
    active = peak = 0
    for _, change in sorted(transitions):
        active += change
        peak = max(peak, active)
    return {'jobs': len(rows), 'physical_gpu_hours': sum(row['physical_gpus']*row['elapsed_seconds']/3600
                                                       for row in rows),
            'maximum_simultaneous_physical_gpus_observed': peak,
            'all_terminal': all(row['state'].split()[0] in ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT',
                                                          'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED')
                                for row in rows)}


def collect(output, *, authorization_file=None):
    authorization = load_authorization(ROOT, authorization_file or 'toy_exploration_20261129.authorization.json')
    family = budget_authorizations(authorization_file) if authorization_file is not None else None
    submissions = {}
    for path in RUNS.glob('toy-*/submission.json'):
        item = json.loads(path.read_text())
        if item.get('session_uuid') == authorization['agent_session_uuid'] and item.get('job_id'):
            config_path = path.parent/'approved-config.json'
            config = json.loads(config_path.read_text()) if config_path.exists() else None
            if family is not None and (config is None or config.get('authorization_file') not in family):
                continue
            # Torch-only compatibility probes declare their allocation in submission.json.
            physical = config['allocation']['physical_gpus'] if config is not None else item['physical_gpus']
            if 'physical_gpus' in item and item['physical_gpus'] != physical:
                raise ValueError('Conflicting frozen physical allocation')
            submissions[str(item['job_id'])] = {'run': path.parent.name,
                                               'physical_gpus': physical}
    command = ['env', 'TZ=UTC', 'sacct', '-X', '-n', '-P', '-j', ','.join(sorted(submissions)),
               '--format=JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,AllocTRES']
    result = subprocess.run(['ssh', 'amd', shlex.join(command)], check=True, capture_output=True,
                            text=True, timeout=60)
    rows = []
    for line in result.stdout.splitlines():
        job, state, exit_code, start, end, elapsed, tres = line.split('|')
        if job not in submissions:
            raise ValueError('Unexpected scheduler row outside this session')
        rows.append({'job_id': job, **submissions[job], 'state': state, 'exit_code': exit_code,
                     'start_utc': start, 'end_utc': end, 'elapsed_seconds': int(elapsed), 'allocated_tres': tres})
    if {row['job_id'] for row in rows} != submissions.keys() or len(rows) != len(submissions):
        raise ValueError('Missing or duplicate scheduler records')
    captured = datetime.datetime.now(datetime.UTC)
    value = {'captured_at_utc': captured.isoformat(), 'session_uuid': authorization['agent_session_uuid'],
             'summary': summarize(rows, captured), 'jobs': rows,
             'gpu_count_source': 'Frozen per-job physical allocation. Slurm does not expose GPU TRES on these partitions.',
             'includes': 'Initialization, generation, optimization, evaluation, failures and final saving. No queued time.',
             'raw_scheduler_command': command}
    if authorization_file is not None:
        value['authorization_file'] = authorization_file
        value['shared_budget_authorization_files'] = sorted(family)
        value['budget_gpu_hours'] = authorization['maximum_allocated_gpu_seconds']/3600
        value['prior_exploration_gpu_hours'] = authorization['prior_exploration_gpu_hours']
        value['combined_gpu_hours'] = value['summary']['physical_gpu_hours']+authorization['prior_exploration_gpu_hours']
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, value)
    print(json.dumps(value['summary']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--authorization-file', choices=COUNTDOWN_SAMPLED_AUTHORIZATIONS)
    args = parser.parse_args()
    collect(args.output, authorization_file=args.authorization_file)
