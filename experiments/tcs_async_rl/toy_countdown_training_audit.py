"""Audit archived training batches, including masking and exact arithmetic."""

import argparse
import collections
import json
import math
import random
from pathlib import Path

from experiments.tcs_async_rl.countdown_artifacts import numeric_rows, summarize_rows
from experiments.tcs_async_rl.countdown_independent_audit import verify_rows
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.native_metrics import read_native_metrics
from experiments.tcs_async_rl.rl_archive import read_index
from experiments.tcs_async_rl.toy_finalize_inference import read_trace


def audit_batch(directory, summary):
    archived = read_index(directory)[summary['path']]
    if archived['sha256'] != summary['sha256']:
        raise ValueError('Archived batch differs from its producer summary')
    rows = numeric_rows(read_trace(directory, summary['path']))
    recomputed = summarize_rows(rows)
    if any(recomputed[key] != summary[key] for key in recomputed):
        raise ValueError('Saved training metrics disagree with raw trajectories')
    groups = collections.defaultdict(list)
    masked, active = 0, 0
    for row in rows:
        length = row['response_length']
        mask = row['loss_mask']
        if (not 0 < length <= len(row['tokens']) or not all(bit in (0, 1) for bit in mask)
                or not all(math.isfinite(lp) for lp in row['rollout_log_probs']) or sum(mask) == 0):
            raise ValueError('Invalid training token/log-probability alignment')
        masked += length-sum(mask)
        active += sum(mask)
        groups[row['group_index']].append(row)
    if len(rows) != 64 or len(groups) != 8:
        raise ValueError('Countdown main batch must contain8 groups of8 answers')
    group_rows = []
    for group in groups.values():
        prefix = lambda row: row['tokens'][:-row['response_length']]
        if (len(group) != 8 or len({str(row['metadata']['source_row']) for row in group}) != 1
                or any(prefix(row) != prefix(group[0]) for row in group)):
            raise ValueError('Training groups mix question IDs or actual prompt tokens')
        shaped = [row['reward']['reward'] for row in group]
        terminal = [row['reward']['terminal_reward'] for row in group]
        group_rows.append({'source_row': group[0]['metadata']['source_row'],
                           'solvable': group[0]['reward']['solvable'],
                           'shaped_varied': len(set(shaped)) > 1, 'terminal_varied': len(set(terminal)) > 1,
                           'shaped_rewards': shaped, 'terminal_rewards': terminal})
    rng = random.Random(20261129)
    examples = {}
    for name, eligible in [('success', [i for i, row in enumerate(rows) if row['reward']['solved']]),
                            ('failure', [i for i, row in enumerate(rows) if not row['reward']['solved']])]:
        if eligible:
            index = rng.choice(eligible)
            examples[name] = {'sample_index': index, 'sample': rows[index]}
    return {'trace': summary['path'], 'optimizer_step': summary['optimizer_step'], 'archive': archived,
            'summary': recomputed, 'groups': group_rows,
            'verified_assistant_tokens': active, 'masked_observation_tokens': masked,
            'independent_arithmetic': verify_rows(rows, trace=summary['path']), 'raw_examples': examples}


def audit(directory):
    updates = len(read_native_metrics(directory, allow_pending=True, require_publication=True))
    archived = read_index(directory)
    batches = [json.loads(path.read_text()) for path in sorted((directory/'training-summaries').glob('*.json'))]
    candidates = [row for row in batches if row['optimizer_step'] < updates and row['path'] in archived]
    if not candidates:
        raise ValueError('No completed, published optimizer batch has an immutable archive yet')
    selected = {row['optimizer_step']: row for row in (candidates[0], candidates[-1])}
    return {'run': directory.name, 'published_updates_at_snapshot': updates,
            'selection': 'First and latest completed, published and archived training batch at snapshot time.',
            'batches': [audit_batch(directory, summary) for summary in selected.values()]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = [audit(directory) for directory in args.directory]
    write_json(args.output, {'runs': results, 'new_model_inference': False, 'new_optimizer_updates': 0,
                           'example_sampling': 'Uniform within success/failure strata, fixed seed20261129.'})
    print(json.dumps([{'run': row['run'], 'batches': len(row['batches']),
                       'solves_verified': sum(batch['independent_arithmetic']['solves'] for batch in row['batches'])}
                      for row in results]))
