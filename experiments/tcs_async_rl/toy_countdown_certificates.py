"""Re-enumerate every prepared task's exact solving subsets. No model inference."""

import argparse
import json
import time
from pathlib import Path

from experiments.tcs_async_rl.countdown_math import band_of, solving_subsets
from experiments.tcs_async_rl.countdown_prepare import task_key
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256


def audit(source, output):
    started = time.monotonic()
    files = [source/'train-mixed.jsonl', source/'development-mixed.jsonl',
             *sorted((source/'protected-eval').glob('*.jsonl'))]
    unique, certificates, provenance = {}, [], {}
    for path in files:
        provenance[str(path.relative_to(source))] = file_sha256(path)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = task_key(row)
            if key in unique and unique[key]['subsets'] != row['subsets']:
                raise ValueError('Duplicate pairs have contradictory labels')
            unique[key] = row
    for index, (key, row) in enumerate(unique.items()):
        if (row['n'] != 4 or len(row['numbers']) != 10 or len(set(row['numbers'])) != 10
                or any(type(number) is not int or not 2 <= number <= 99 for number in row['numbers'])):
            raise ValueError('Task violates the declared card domain')
        actual = len(solving_subsets(row['numbers'], int(row['target'])))
        if actual != row['subsets']:
            raise ValueError(f"Incorrect exact certificate for {row['id']}")
        if row['band'] != 'b4_5digit' and band_of(actual) != row['band']:
            raise ValueError('Count-based difficulty band disagrees with the exact certificate')
        certificates.append({'id': row['id'], 'numbers': list(key[0]), 'target': key[1],
                             'recomputed_solving_subsets': actual})
        if index % 500 == 0:
            print(json.dumps({'verified': index, 'seconds': round(time.monotonic()-started, 1)}), flush=True)
    result = {'passed': True, 'unique_tasks': len(unique), 'certified_impossible': sum(
        row['recomputed_solving_subsets'] == 0 for row in certificates),
        'input_sha256': provenance, 'seconds': time.monotonic()-started, 'certificates': certificates,
        'new_model_inference': False, 'uses_original_exhaustive_enumerator': True,
        'limit': 'Recomputation of the original exact algorithm, not an independent algorithmic proof.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source, args.output)
    print(json.dumps({key: value for key, value in result.items() if key != 'certificates'}))
