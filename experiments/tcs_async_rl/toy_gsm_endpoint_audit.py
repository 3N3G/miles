"""Pair all frozen GSM endpoints and retain randomly chosen corrections and regressions."""

import argparse
import collections
import json
import random
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.toy_finalize_inference import read_trace


def audit(directory):
    final = json.loads((directory/'toy-finalization.json').read_text())
    if not final['coverage']['all_source_traces_covered']:
        raise ValueError('Require fully verified source coverage')
    config = json.loads((directory/'approved-config.json').read_text())
    if config['benchmark'] != 'gsm8k':
        raise ValueError('This audit expects binary GSM rewards')
    points = [json.loads((directory/'evaluations/baseline.json').read_text()),
              json.loads((directory/f"evaluations/updates-{final['optimizer_updates']:06d}.json").read_text())]
    phases = []
    for point in points:
        rows = read_trace(directory, point['responses'])
        values = {str(row['metadata']['source_row']): row for row in rows}
        if len(values) != len(rows) or {key: row['reward'] for key, row in values.items()} != point['scores']:
            raise ValueError('Portable answers and frozen scores disagree')
        phases.append(values)
    before, after = phases
    if before.keys() != after.keys():
        raise ValueError('Endpoint question IDs changed')
    corrected, regressed = [], []
    for key in sorted(before):
        if before[key]['prompt'] != after[key]['prompt'] or before[key]['label'] != after[key]['label']:
            raise ValueError('Endpoint inputs or reference answers changed')
        if before[key]['reward'] == 0 and after[key]['reward'] == 1:
            corrected.append(key)
        if before[key]['reward'] == 1 and after[key]['reward'] == 0:
            regressed.append(key)
    rng = random.Random(20261129)
    examples = {}
    for name, keys in [('correction', corrected), ('regression', regressed)]:
        if keys:
            key = rng.choice(keys)
            examples[name] = {'question_id': key, 'before': before[key], 'after': after[key]}
    return {'run': directory.name, 'questions': len(before), 'optimizer_updates': final['optimizer_updates'],
            'paired_counts_match': len(corrected) == final['paired']['wrong_to_right']
                                   and len(regressed) == final['paired']['right_to_wrong'],
            'corrected': corrected, 'regressed': regressed,
            'corrections_without_initial_box_marker': [key for key in corrected if '\\boxed{' not in before[key]['response']],
            'regressions_with_final_cap': [key for key in regressed if after[key]['status'] == 'truncated'],
            'before_statuses': dict(collections.Counter(row['status'] for row in before.values())),
            'after_statuses': dict(collections.Counter(row['status'] for row in after.values())),
            'example_seed': 20261129,
            'example_sampling': 'One uniformly chosen question per correction/regression stratum. Not typical answers.',
            'examples': examples, 'source_hf': json.loads((directory/'final-publication.json').read_text())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [audit(directory) for directory in args.directory]
    if not all(row['paired_counts_match'] for row in rows):
        raise ValueError('Raw endpoint pairs disagree with published counts')
    write_json(args.output, {'runs': rows, 'new_model_inference': False})
    print(json.dumps([{key: row[key] for key in ('run', 'questions', 'before_statuses', 'after_statuses')}
                      for row in rows]))
