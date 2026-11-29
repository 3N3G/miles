"""Compare expected Countdown success using original questions as uncertainty units."""

import argparse
import collections
import json
import math
import random
import statistics
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.gsm8k_time_comparison import allocation_clock
from experiments.tcs_async_rl.toy_inference_profiles import (
    COUNTDOWN_COMMON_PROFILE, COUNTDOWN_COMMON_RUNTIME, validate_observed_profile,
)


def paired_change(before, after, *, seed=20261129, resamples=10000):
    if not before or before.keys() != after.keys():
        raise ValueError('Pair the same nonempty original question IDs')
    gains = [after[key] - before[key] for key in sorted(before)]
    if not all(math.isfinite(value) for value in gains):
        raise ValueError('Nonfinite question-level difference')
    rng = random.Random(seed)
    boot = sorted(statistics.mean(rng.choices(gains, k=len(gains))) for _ in range(resamples))
    return {'questions': len(gains), 'before_mean': statistics.mean(before.values()),
            'after_mean': statistics.mean(after.values()), 'change': statistics.mean(gains),
            'paired_question_bootstrap_95_interval': [boot[int(.025*resamples)], boot[int(.975*resamples)]],
            'bootstrap_seed': seed, 'resamples': resamples,
            'uncertainty_unit': 'Original questions with averaged sampled answers. No training-seed uncertainty.'}


def summarize(directory):
    config = json.loads((directory/'approved-config.json').read_text())
    protocol = config['stochastic_validation']
    final = json.loads((directory/'toy-inference-finalization.json').read_text())
    if (not final['coverage']['all_source_traces_covered'] or final['optimizer_updates'] != 0
            or not final['independent_arithmetic']['independent_arithmetic_and_model_action_passed']):
        raise ValueError('Require complete zero-update inference, reward replay and independent arithmetic')
    if protocol['source_policy'] != 'initial_hf' and not final['reload']['published_weight_checksums_equal']:
        raise ValueError('The inference policy differs from the saved source policy')
    validated = validate_observed_profile(directory, COUNTDOWN_COMMON_PROFILE, COUNTDOWN_COMMON_RUNTIME)
    if (validated['eval_temperature'] != 1 or validated['eval_top_k'] != -1
            or validated['eval_top_p'] != 1 or validated['eval_max_response_len'] != 16384):
        raise ValueError('Stochastic sampler differs from the declared protocol')
    with (directory/'validation.jsonl').open() as stream:
        inputs = [json.loads(line) for line in stream]
    summary = json.loads((directory/'evaluations/baseline.json').read_text())
    outcomes = summary['outcomes']
    if set(outcomes) != {str(row['metadata']['source_row']) for row in inputs}:
        raise ValueError('Inference outcomes differ from declared replica IDs')
    grouped = collections.defaultdict(list)
    for row in inputs:
        meta = row['metadata']
        grouped[meta['evaluation_question_id']].append((meta, outcomes[str(meta['source_row'])]))
    questions = {}
    for question, values in grouped.items():
        if (len(values) != protocol['replicas']
                or {meta['stochastic_replica'] for meta, _ in values} != set(range(protocol['replicas']))
                or len({meta['evaluation_sampling_seed'] for meta, _ in values}) != protocol['replicas']):
            raise ValueError('Missing, duplicated or identically seeded replicas')
        task = values[0][0]['countdown_task']
        if any(meta['countdown_task'] != task for meta, _ in values):
            raise ValueError('Replicas changed the original arithmetic task')
        questions[question] = {'solvable': task['subsets'] > 0, 'band': task['band'],
            'solve': statistics.mean(outcome['solved'] for _, outcome in values),
            'give_up': statistics.mean(outcome['gave_up'] for _, outcome in values),
            'return': statistics.mean(outcome['reward'] for _, outcome in values),
            'cap': statistics.mean(outcome['capped'] for _, outcome in values)}
    counts = config['partitions']
    if (len(questions) != counts['unique_development_questions']
            or sum(row['solvable'] for row in questions.values()) != counts['unique_solvable_questions']):
        raise ValueError('Unique validation question counts changed')
    allow = {row['metadata']['allow_give_up'] for row in inputs}
    if len(allow) != 1:
        raise ValueError('Tool availability changed within one screen')
    fp32 = bool(validated.get('sglang_enable_fp32_lm_head', False))
    profile = protocol.get('profile', 'native')
    backend = validated.get('sglang_attention_backend')
    deterministic = bool(validated.get('sglang_enable_deterministic_inference', False))
    training_seconds = 0
    if protocol['source_policy'] != 'initial_hf':
        source = directory.parent/protocol['source_policy']
        frozen = json.loads((source/'toy-finalization.json').read_text())
        training_seconds = allocation_clock(frozen['scheduler'], 'America/Chicago')[2]
    cohort = protocol.get('evaluation_set', 'development')
    return {'run': directory.name, 'source_policy': protocol['source_policy'], 'evaluation_set': cohort,
            'baseline_key': f"set={cohort};replicas={protocol['replicas']};profile={profile};giveup={next(iter(allow))};fp32={fp32};backend={backend};det={deterministic}",
            'source_training_seconds': training_seconds, 'questions': questions,
            'answers': len(inputs), 'unique_questions': len(questions), 'replicas': protocol['replicas'],
            'screen_allocated_seconds': allocation_clock(final['scheduler'], 'America/Chicago')[2],
            'hf': json.loads((directory/'final-publication.json').read_text())}


def compare(rows):
    baselines = {}
    for row in rows:
        if row['source_policy'] == 'initial_hf':
            if row['baseline_key'] in baselines:
                raise ValueError('Choose one predeclared initial baseline per inference configuration')
            baselines[row['baseline_key']] = row
    results = []
    for row in rows:
        if row['source_policy'] == 'initial_hf':
            continue
        baseline = baselines[row['baseline_key']]
        comparisons = {}
        for label, metric, cohort in [('solvable_success', 'solve', True),
                                       ('correct_give_up', 'give_up', False),
                                       ('false_give_up', 'give_up', True),
                                       ('shaped_return', 'return', None), ('cap_fraction', 'cap', None)]:
            select = lambda source: {key: item[metric] for key, item in source['questions'].items()
                                      if cohort is None or item['solvable'] == cohort}
            comparisons[label] = paired_change(select(baseline), select(row))
        results.append({'run': row['run'], 'source_policy': row['source_policy'],
                        'initial_baseline': baseline['run'], 'baseline_key': row['baseline_key'],
                        'training_seconds': row['source_training_seconds'], 'comparisons': comparisons})
    return results


def plot(results, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, max(4, .55*len(results))), layout='constrained')
    for index, row in enumerate(results):
        point = row['comparisons']['solvable_success']
        lo, hi = point['paired_question_bootstrap_95_interval']
        color = '#D55E00' if 'cispo' in row['source_policy'] else '#0072B2'
        ax.errorbar(100*point['change'], index,
                    xerr=[[100*(point['change']-lo)], [100*(hi-point['change'])]],
                    color=color, marker='o', capsize=4)
    ax.axvline(0, color='black', linewidth=.8)
    ax.set(yticks=list(range(len(results))), yticklabels=[row['source_policy'] for row in results],
           xlabel='Sampled solve-rate change (percentage points, paired-question95% interval)')
    ax.grid(axis='x', alpha=.2)
    for suffix in ('png', 'pdf'):
        fig.savefig(output/f'stochastic-solve-gains.{suffix}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [summarize(directory) for directory in args.directory]
    comparisons = compare(rows)
    write_json(args.output/'analysis.json', {'screens': rows, 'comparisons': comparisons, 'significance_claims': False})
    plot(comparisons, args.output)
    print(json.dumps(comparisons))
