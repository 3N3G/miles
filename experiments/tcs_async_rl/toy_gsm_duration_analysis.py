"""Compare existing short and long policies under the qualified GSM reference."""

import argparse
import json
import random
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.gsm8k_results import paired_accuracy
from experiments.tcs_async_rl.gsm8k_time_comparison import allocation_clock
from experiments.tcs_async_rl.toy_common_gsm_analysis import load
from experiments.tcs_async_rl.toy_gsm_analysis import seed_summary


def compare(short, long, runs):
    key = lambda item: ('cispo' if '-cispo-' in item['source_policy'] else 'reference', item['seed'])
    a, b = {key(item): item for item in short}, {key(item): item for item in long}
    expected = {(arm, seed) for arm in ('reference', 'cispo') for seed in (1701, 1702, 1703)}
    if len(short) != 6 or len(long) != 6 or a.keys() != expected or b.keys() != expected:
        raise ValueError('Require six short and six long policies with matched loss and training seeds')
    rows = []
    for arm, seed in sorted(expected):
        before, after = a[arm, seed], b[arm, seed]
        if any(before[field] != after[field] for field in ('model', 'profile', 'runtime', 'validation_sha256')):
            raise ValueError('Duration comparison changed the model or measurement setup')
        if before['rows'].keys() != after['rows'].keys():
            raise ValueError('Duration comparison changed question identities')
        for qid in before['rows']:
            if any(before['rows'][qid][field] != after['rows'][qid][field] for field in ('prompt', 'label')):
                raise ValueError('Duration comparison changed a formatted prompt or reference')
        paired = paired_accuracy(before['point']['scores'], after['point']['scores'], seed=20261129)
        paired.pop('bonferroni_two_comparisons_p')
        paired.pop('mcnemar_two_sided_exact_p')
        details = {}
        for label, item in [('short', before), ('long', after)]:
            source = json.loads((runs/item['source_policy']/'toy-finalization.json').read_text())
            _, _, seconds = allocation_clock(source['scheduler'], 'America/Chicago')
            details[label] = {'run': item['source_policy'], 'cold_run': item['run'],
                              'correct': item['point']['correct'], 'updates': source['optimizer_updates'],
                              'allocated_seconds': seconds,
                              'scheduler': source['scheduler'], 'hf': item['hf']}
        examples, rng = {}, random.Random(20261129)
        for label, old, new in [('correction', 0, 1), ('regression', 1, 0)]:
            eligible = sorted(qid for qid in before['rows']
                              if before['rows'][qid]['reward'] == old and after['rows'][qid]['reward'] == new)
            if eligible:
                qid = rng.choice(eligible)
                examples[label] = {'question_id': qid, 'short': before['rows'][qid], 'long': after['rows'][qid]}
        rows.append({'arm': arm, 'seed': seed, 'paired': paired, 'raw_examples': examples, **details})
    return {'trials': rows, 'seed_summary': seed_summary(rows), 'significance_claims': False,
            'direction': 'Long minus short exact development accuracy',
            'example_sampling': 'Seed20261129, uniformly within each correction/regression stratum.',
            'limits': ['Secondary analysis selected after seeing some endpoints.',
                       'Two durations cannot establish a plateau. Three observed training seeds.',
                       'One common-runtime cold engine per learned policy. Reused development data.',
                       'Allocation includes initialization, evaluation and saving. No queued time.',
                       'Long runs have more update-direction observation points.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    short = [load(args.runs/f'toy-gsm-reducer-response-{arm}-s{seed}-v1')
             for arm in ('grpo', 'cispo') for seed in (1701, 1702, 1703)]
    long = [load(args.runs/f'toy-gsm-reference2-{arm}-s{seed}-v1')
            for arm in ('grpo', 'cispo') for seed in (1701, 1702, 1703)]
    args.output.mkdir(parents=True, exist_ok=False)
    result = compare(short, long, args.runs)
    write_json(args.output/'duration-comparison.json', result)
    print(json.dumps(result['seed_summary']))
