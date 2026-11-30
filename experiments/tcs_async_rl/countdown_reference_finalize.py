"""Finalize the independent fixed-prefix diagnostic without claiming accuracy."""

import argparse
import json
import math
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_archive import archive_snapshot
from experiments.tcs_async_rl.rl_job_state import record
from experiments.tcs_async_rl.toy_finalize_inference import verify_zero_updates
from experiments.tcs_async_rl.watch_group import remote_state


def finalize(directory):
    verify_zero_updates(directory)
    submission = json.loads((directory/'submission.json').read_text())
    scheduler = remote_state(submission['job_id'])
    monitor = json.loads((directory/'monitor-complete.json').read_text())
    if scheduler['state'] != 'COMPLETED' or scheduler['exit_code'] != '0:0' or monitor['remaining_trace_files']:
        raise ValueError('Require successful terminal diagnostic and drained observer')
    results = json.loads((directory/'reference-results.json').read_text())
    cases = json.loads((directory/'prefixes.json').read_text())['cases']
    config = json.loads((directory/'approved-config.json').read_text())['inference_reference_probe']
    expected = len(cases)*sum(config['request_batch_sizes'])*config['repeats']
    if len(results['reference']) != len(cases) or len(results['engine']) != expected:
        raise ValueError('Independent diagnostic did not finish every fixed-prefix comparison')
    if any(not math.isfinite(r[k]) for r in results['engine']
           for k in ('engine_logprob', 'reference_logprob', 'reference_top1_gap')):
        raise ValueError('Nonfinite diagnostic outputs')
    summary = {'cases': len(cases), 'next_token_comparisons': len(results['engine']),
               'reference_top1_disagreements': sum(r['reference_top1_gap'] > 0 for r in results['engine']),
               'maximum_reference_top1_gap': max(r['reference_top1_gap'] for r in results['engine']),
               'accuracy_estimate': False, 'exact_output_agreement_required': False,
               'optimizer_updates': 0, 'scheduler': scheduler}
    write_json(directory/'reference-finalization.json', summary)
    hf = archive_snapshot(directory)
    write_json(directory/'final-publication.json', hf)
    repo = Path(__file__).resolve().parents[2]
    evidence = Path('experiments/tcs_async_rl/evidence/toy_trials')/(directory.name+'.json')
    write_json(repo/evidence, {**summary, 'run': directory.name, 'hf': hf})
    import subprocess

    subprocess.run(['git','add',str(evidence)], cwd=repo, check=True)
    subprocess.run(['git','commit','--only','-m','Verify independent Countdown fixed-prefix diagnostic',
                    '--',str(evidence)], cwd=repo, check=True)
    record(repo, {'job_id': submission['job_id'], 'run': directory.name, 'status': 'COMPLETED', 'hf': hf},
           summary='Finished independent fixed-prefix diagnostic without a text-agreement gate',
           next_action='Finish all sampled policy comparisons and protected measurement.')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    print(json.dumps(finalize(parser.parse_args().directory)))
