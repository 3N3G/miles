"""Count accepted training exposures and useful reward groups for each overfit question."""

import argparse
import collections
import json
import random
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.toy_finalize_inference import read_trace


def audit(directory, output):
    result = json.loads((directory / 'toy-finalization.json').read_text())
    config = json.loads((directory / 'approved-config.json').read_text())
    if not config['partitions'].get('evaluation_overlaps_training') or not result['coverage']['all_source_traces_covered']:
        raise ValueError('Require a finalized training-subset diagnostic')
    arm = json.loads((directory / 'resolved-config.json').read_text())['arm']
    selected = next(row for row in config['arms'] if row['id'] == arm)
    updates = result['optimizer_updates']
    stats, examples = collections.defaultdict(collections.Counter), collections.defaultdict(dict)
    rng, unique_per_update = random.Random(20261129), []
    for step in range(updates):
        rows = read_trace(directory, f'rollout_data/rollout-{step}.jsonl.gz')
        if len(rows) != selected['global_batch_size']:
            raise ValueError('Accepted batch size changed')
        groups = collections.defaultdict(list)
        for row in rows:
            key = str(row['metadata']['source_row'])
            item = stats[key]
            phase = 'early' if step < updates // 2 else 'late'
            for prefix in ('', phase + '_'):
                item[prefix + 'answers'] += 1
                item[prefix + 'correct'] += row['reward']
            item['response_tokens'] += row['response_length']
            item['caps'] += row['status'] == 'truncated'
            category = 'correct' if row['reward'] else 'incorrect'
            count = item['correct'] if row['reward'] else item['answers'] - item['correct']
            if rng.randrange(count) == 0:
                examples[key][category] = {'optimizer_step': step, 'sample': row}
            groups[row['group_index']].append(row)
        for values in groups.values():
            identities = {(str(row['metadata']['source_row']), row['prompt'], row['label']) for row in values}
            if len(identities) != 1 or len(values) != selected['n_samples_per_prompt']:
                raise ValueError('Prompt groups have mixed identities or wrong fanout')
            key = str(values[0]['metadata']['source_row'])
            stats[key]['groups'] += 1
            stats[key]['varied_groups'] += len({row['reward'] for row in values}) > 1
        unique_per_update.append(len({str(row['metadata']['source_row']) for row in rows}))
        if step % 20 == 0:
            print(json.dumps({'run': directory.name, 'audited_optimizer_updates': step + 1, 'total': updates}), flush=True)
    for item in stats.values():
        item['sampled_accuracy'] = item['correct'] / item['answers']
        item['mean_response_tokens'] = item['response_tokens'] / item['answers']
        item['varied_group_fraction'] = item['varied_groups'] / item['groups']
    output.mkdir(exist_ok=False)
    summary = {'run': directory.name, 'optimizer_updates': updates, 'questions': dict(stats),
               'source_hf': json.loads((directory / 'final-publication.json').read_text()),
               'all_accepted_groups_checked': True, 'unique_questions_per_update': unique_per_update,
               'reservoir_seed': 20261129, 'no_new_inference': True}
    write_json(output / 'question-statistics.json', summary)
    write_json(output / 'random-correct-incorrect-examples.json', dict(examples))
    print(json.dumps({'run': directory.name, 'complete': True, 'questions': len(stats)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.directory, args.output)
