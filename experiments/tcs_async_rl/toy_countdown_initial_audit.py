"""Measure initial greedy disagreement at identical weights and input tokens. No new inference."""

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_finalize_inference import read_trace


def initial(directory):
    point = json.loads((directory/'evaluations/baseline.json').read_text())
    name = point['responses']
    try:
        compressed = (directory/name).read_bytes()
    except FileNotFoundError:
        rows = read_trace(directory, name)
    else:
        if hashlib.sha256(compressed).hexdigest() != point['sha256']:
            raise ValueError('Initial trace differs from its producer checksum')
        rows = [json.loads(line) for line in gzip.decompress(compressed).decode().splitlines()]
    by_id = {str(row['metadata']['source_row']): row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError('Repeated initial question ID')
    with (directory/'events/main.jsonl').open() as stream:
        events = [json.loads(line) for line in stream]
    checksums = next(row['engine_checksums'] for row in events
                     if row['type'] == 'inference_engine_weight_checksum' and row['rollout_id'] == -1)
    validated = json.loads((directory/'validated-native-arguments.json').read_text())['validated']
    settings = {key: value for key, value in validated.items() if key.startswith('eval_') or key.startswith('sglang_')}
    remote = json.loads((directory/'submission.json').read_text())['remote_run']
    if 'eval_datasets' in settings:
        settings['eval_datasets'] = [value.replace(remote, '<RUN>') for value in settings['eval_datasets']]
    for key in ('eval_prompt_data', 'eval_config', 'sglang_port', 'sglang_router_port', 'sglang_router_ip'):
        settings.pop(key, None)
    return by_id, checksums, settings


def audit(runs):
    result, pooled = [], {}
    for condition in ('solvable', 'mixed', 'mixed-giveup'):
        a = runs/f'toy-cd-4b-{condition}-grpo-s1701-v3'
        b = runs/f'toy-cd-4b-{condition}-cispo-s1701-v3'
        left, lw, ls = initial(a)
        right, rw, rs = initial(b)
        if lw != rw or ls != rs or left.keys() != right.keys():
            raise ValueError('Initial weights, sampling settings or task IDs differ')
        if file_sha256(a/'validation.jsonl') != file_sha256(b/'validation.jsonl'):
            raise ValueError('Initial validation inputs differ')
        disagreement, token_equal = [], 0
        for key in left:
            x, y = left[key], right[key]
            if x['tokens'][:-x['response_length']] != y['tokens'][:-y['response_length']]:
                raise ValueError('Actual input token prefixes differ')
            if x['reward']['solved'] != y['reward']['solved']:
                disagreement.append(key)
            token_equal += x['tokens'] == y['tokens']
        selected = random.Random(20261129).choice(sorted(disagreement)) if disagreement else None
        result.append({'condition': condition, 'runs': [a.name, b.name],
                       'questions': len(left), 'identical_initial_weights': True,
                       'identical_actual_prompt_tokens': True, 'identical_recorded_sampler_settings': True,
                       'weight_digest': hashlib.sha256(json.dumps(lw, sort_keys=True).encode()).hexdigest(),
                       'score_disagreement_questions': len(disagreement),
                       'disagreement_ids': disagreement, 'exact_token_equal_questions': token_equal,
                       'random_disagreement_example': {'question_id': selected, 'left': left[selected],
                                                        'right': right[selected]} if selected else None})
        if condition != 'mixed-giveup':
            for name, rows in ((a.name, left), (b.name, right)):
                pooled[name] = {key: row['reward']['solved'] for key, row in rows.items() if row['reward']['solvable']}
    common = set.intersection(*(set(row) for row in pooled.values()))
    varied = [key for key in sorted(common) if len({row[key] for row in pooled.values()}) > 1]
    return {'comparisons': result, 'new_model_inference': False,
            'four_check_only_initial_engines': {'common_solvable_questions': len(common),
                                               'questions_with_different_greedy_correctness': len(varied),
                                               'varied_question_ids': varied},
            'limit': 'Different hardware executions/batch schedules. This does not isolate the responsible kernel.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = audit(args.runs)
    write_json(args.output, result)
    print(json.dumps([{key: row[key] for key in ('condition', 'questions', 'score_disagreement_questions',
                                               'exact_token_equal_questions')} for row in result['comparisons']]))
