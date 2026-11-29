"""Check two fresh GSM numerical references before comparing learned policies."""

import argparse
import json
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.toy_common_gsm_analysis import load
from experiments.tcs_async_rl.toy_finalize_inference import checksum_events
from experiments.tcs_async_rl.toy_inference_profiles import MINIMUM_EXACT_TOKEN_FRACTION


def compare(left, right, *, equal_weights):
    if (left['source_policy'] != 'initial_hf' or right['source_policy'] != 'initial_hf'
            or any(left[key] != right[key] for key in ('model', 'profile', 'runtime', 'validation_sha256'))
            or left['rows'].keys() != right['rows'].keys() or len(left['rows']) != 256):
        raise ValueError('Require two fresh references with the same256 questions and measurement profile')
    a, b = left['rows'], right['rows']
    for key in a:
        if a[key]['tokens'][:-a[key]['response_length']] != b[key]['tokens'][:-b[key]['response_length']]:
            raise ValueError('Actual model input tokens changed')
    changed = [key for key in a if a[key]['reward'] != b[key]['reward']]
    exact = sum(a[key]['tokens'] == b[key]['tokens'] for key in a)
    solved = [sum(row['reward'] for row in phase.values()) for phase in (a, b)]
    return {'questions': len(a), 'exact_token_sequences': exact, 'score_disagreement_ids': changed,
            'published_weights_equal': equal_weights, 'solved': solved,
            'passed': equal_weights and not changed and min(solved) > 0
                      and exact/len(a) >= MINIMUM_EXACT_TOKEN_FRACTION,
            'criterion': {'minimum_exact_token_fraction': MINIMUM_EXACT_TOKEN_FRACTION,
                          'maximum_score_disagreements': 0, 'require_nonzero_solves': True},
            'preselected_baseline': left['run'],
            'model': left['model'], 'profile': left['profile'], 'runtime': left['runtime'],
            'source_evidence': [{'run': item['run'], 'hf': item['hf']} for item in (left, right)]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left', type=Path, required=True)
    parser.add_argument('--right', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    weights = [checksum_events(path)[0]['engine_checksums'] for path in (args.left, args.right)]
    result = compare(load(args.left), load(args.right), equal_weights=weights[0] == weights[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result))
    if not result['passed']:
        raise SystemExit(1)
