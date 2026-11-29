"""Audit the actual accepted question distribution in completed Countdown training."""

import argparse
import collections
import json
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.toy_finalize_inference import read_trace


def audit(directory):
    final = json.loads((directory/'toy-finalization.json').read_text())
    train = {str(row['metadata']['source_row']): row['metadata']['countdown_task']
             for line in (directory/'train.jsonl').open() if (row := json.loads(line))}
    all_questions, groups_by_band, batches = collections.Counter(), collections.Counter(), []
    for step in range(final['optimizer_updates']):
        summary = json.loads((directory/'training-summaries'/f'{step:06d}.json').read_text())
        rows = read_trace(directory, summary['path'])
        groups = collections.defaultdict(list)
        for row in rows:
            groups[row['group_index']].append(row)
        if len(rows) != 64 or len(groups) != 8 or any(len(group) != 8 for group in groups.values()):
            raise ValueError('Changed8-question by8-answer optimizer batch')
        identifiers, bands = [], collections.Counter()
        for group in groups.values():
            ids = {str(row['metadata']['source_row']) for row in group}
            if len(ids) != 1:
                raise ValueError('One training group mixes question identities')
            identifier = ids.pop()
            task = train[identifier]
            if any(row['metadata']['countdown_task'] != task for row in group):
                raise ValueError('Accepted training arithmetic task differs from its frozen input')
            identifiers.append(identifier)
            band = task['band'] if task['subsets'] else 'impossible'
            bands[band] += 1
            groups_by_band[band] += 1
            all_questions[identifier] += 1
        batches.append({'optimizer_step': step, 'question_draws': identifiers,
                        'distinct_questions': len(set(identifiers)), 'bands': dict(bands)})
        print(directory.name, step+1, '/', final['optimizer_updates'], flush=True)
    windows = []
    for label, selected in [('first5', batches[:5]), ('last5', batches[-5:])]:
        bands = collections.Counter()
        for batch in selected:
            bands.update(batch['bands'])
        windows.append({'window': label, 'updates': len(selected), 'question_draws': 8*len(selected),
                        'band_draws': dict(bands),
                        'distinct_questions': len({q for batch in selected for q in batch['question_draws']})})
    return {'run': directory.name, 'optimizer_updates': final['optimizer_updates'],
            'accepted_answers': final['optimizer_updates']*64, 'accepted_question_draws': sum(all_questions.values()),
            'unique_training_questions_used': len(all_questions), 'training_questions_available': len(train),
            'question_exposures': dict(all_questions), 'groups_by_band': dict(groups_by_band),
            'windows': windows, 'batches': batches,
            'limit': 'Accepted batches only. Rejected or still-generating trajectories are not counted. No causal attribution.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {'runs': [audit(path) for path in args.directory],
                            'new_model_inference': False, 'new_optimizer_updates': 0})
