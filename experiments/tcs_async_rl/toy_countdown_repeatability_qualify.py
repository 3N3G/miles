"""Qualify the predeclared common4B measurement pipeline using two fresh engines."""

import argparse
import json
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_finalize_inference import checksum_events, read_trace
from experiments.tcs_async_rl.toy_inference_profiles import (
    COUNTDOWN_COMMON_PROFILE, COUNTDOWN_COMMON_RUNTIME, MINIMUM_EXACT_TOKEN_FRACTION, REPEATABILITY_QUESTIONS,
    model_identity, qualification_passes,
)


def qualify(directories, output):
    if len(directories) != 2:
        raise ValueError('Require both predeclared independent engines')
    models, weights, phases, evidence, input_hashes = [], [], [], [], []
    for directory in directories:
        config = json.loads((directory/'approved-config.json').read_text())
        result = json.loads((directory/'toy-inference-finalization.json').read_text())
        parsed = json.loads((directory/'validated-native-arguments.json').read_text())['validated']
        runtime = json.loads((directory/'inference-runtime.json').read_text())
        engines = [json.loads(line)['server_info'] for line in
                   (directory/'events/inference_controller.jsonl').open()
                   if '"engine_env_report"' in line]
        if (result['optimizer_updates'] or not result['coverage']['all_source_traces_covered']
                or not result['independent_arithmetic']['independent_arithmetic_and_model_action_passed']
                or any(parsed.get(key) != value for key, value in COUNTDOWN_COMMON_PROFILE.items())
                or runtime != COUNTDOWN_COMMON_RUNTIME
                or not engines or any(engine.get(key.removeprefix('sglang_')) != value
                    for engine in engines for key, value in COUNTDOWN_COMMON_PROFILE.items())
                or parsed['eval_top_k'] != 1 or parsed['eval_temperature'] != 1):
            raise ValueError('Incomplete or changed inference repair configuration')
        models.append(model_identity(config['model']))
        input_hashes.append(file_sha256(directory/'validation.jsonl'))
        weights.append(checksum_events(directory)[0]['engine_checksums'])
        rows = read_trace(directory, 'evaluations/baseline.jsonl.gz')
        phases.append({str(row['metadata']['source_row']): row for row in rows})
        evidence.append({'run': directory.name,
                         'hf': json.loads((directory/'final-publication.json').read_text())})
    if models[0] != models[1] or input_hashes[0] != input_hashes[1] or phases[0].keys() != phases[1].keys():
        raise ValueError('Qualification model or inputs changed')
    left, right = phases
    if len(left) != REPEATABILITY_QUESTIONS:
        raise ValueError('Require the declared96 fresh solvable questions')
    for key in left:
        a, b = left[key], right[key]
        if a['tokens'][:-a['response_length']] != b['tokens'][:-b['response_length']]:
            raise ValueError('Actual model input tokens differ')
    changed = [key for key in left if left[key]['reward']['solved'] != right[key]['reward']['solved']]
    exact = sum(left[key]['tokens'] == right[key]['tokens'] for key in left)
    solved = [sum(row['reward']['solved'] for row in phase.values()) for phase in phases]
    result = {'model': models[0], 'profile': COUNTDOWN_COMMON_PROFILE, 'runtime': COUNTDOWN_COMMON_RUNTIME,
              'questions': len(left), 'actual_engine_flags_verified': True,
              'published_weights_equal': weights[0] == weights[1], 'score_disagreement_ids': changed,
              'exact_token_sequences': exact, 'solved': solved,
              'exact_reward_equal': all(left[key]['reward'] == right[key]['reward'] for key in left),
              'criterion': {'minimum_exact_token_fraction': MINIMUM_EXACT_TOKEN_FRACTION, 'maximum_score_disagreements': 0,
                            'require_nonzero_solves': True}, 'source_evidence': evidence}
    result['passed'] = qualification_passes(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = qualify(args.directory, args.output)
    print(json.dumps(result))
    if not result['passed']:
        raise SystemExit(1)
