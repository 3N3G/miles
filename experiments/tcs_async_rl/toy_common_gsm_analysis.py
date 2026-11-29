"""Compare cold GSM policies with identical inputs and one inference profile."""

import argparse
import json
import random
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.gsm8k_results import paired_accuracy
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_gsm_analysis import seed_summary
from experiments.tcs_async_rl.toy_inference_profiles import (
    GSM_COMMON_PROFILE, GSM_REFERENCE_PROFILE, GSM_REFERENCE_RUNTIME, model_identity, validate_observed_profile,
)
from experiments.tcs_async_rl.toy_finalize_inference import read_trace


def paired_seed_contrast(rows):
    by_arm = {arm: {row['seed']: row['paired']['change'] for row in rows if row['arm'] == arm}
              for arm in ('reference', 'cispo')}
    if not all(by_arm.values()):
        return None
    if by_arm['reference'].keys() != by_arm['cispo'].keys():
        raise ValueError('Loss comparison requires matched training seeds')
    seeds = sorted(by_arm['reference'])
    differences = [by_arm['cispo'][seed]-by_arm['reference'][seed] for seed in seeds]
    rng = random.Random(20261129)
    boot = sorted(sum(rng.choices(differences, k=len(seeds)))/len(seeds) for _ in range(10000))
    return {'direction': 'CISPO minus GRPO accuracy gain', 'training_seeds': seeds,
            'individual_differences': differences, 'mean_difference': sum(differences)/len(seeds),
            'observed_paired_seed_bootstrap_95_interval': [boot[250], boot[9750]] if len(seeds) > 1 else None,
            'limit': 'Resamples only the observed paired training seeds. Three seeds give limited precision.'}


def load(directory):
    config = json.loads((directory/'approved-config.json').read_text())
    result = json.loads((directory/'toy-inference-finalization.json').read_text())
    label = config['common_gsm_confirmation']['profile']
    if label not in ('triton', 'triton-reference'):
        raise ValueError('Unknown common GSM measurement profile')
    profile = GSM_REFERENCE_PROFILE if label == 'triton-reference' else GSM_COMMON_PROFILE
    runtime = GSM_REFERENCE_RUNTIME if label == 'triton-reference' else None
    validate_observed_profile(directory, profile, runtime)
    if not result['coverage']['all_source_traces_covered'] or result['optimizer_updates'] != 0:
        raise ValueError('Require finalized zero-update common-profile inference')
    source = config['common_gsm_confirmation']['source_policy']
    if source != 'initial_hf' and not result['reload']['published_weight_checksums_equal']:
        raise ValueError('Cold policy does not match its saved model')
    point = json.loads((directory/'evaluations/baseline.json').read_text())
    if len(point['scores']) != 256:
        raise ValueError('Require all256 fixed development questions')
    if point['correct'] != sum(point['scores'].values()) or point['accuracy'] != point['correct']/256:
        raise ValueError('Published accuracy differs from its question scores')
    rows = read_trace(directory, point['responses'])
    by_id = {str(row['metadata']['source_row']): row for row in rows}
    if len(by_id) != 256 or {key: row['reward'] for key, row in by_id.items()} != point['scores']:
        raise ValueError('Raw answers and frozen scores disagree')
    return {'run': directory.name, 'source_policy': source, 'seed': config['seed'],
            'model': model_identity(config['model']), 'validation_sha256': file_sha256(directory/'validation.jsonl'),
            'point': point, 'rows': by_id, 'profile': profile, 'runtime': runtime,
            'hf': json.loads((directory/'final-publication.json').read_text())}


def compare(baseline, policies):
    if baseline['source_policy'] != 'initial_hf':
        raise ValueError('The common baseline must load the fresh initial policy')
    results, examples = [], []
    for policy in policies:
        if (policy['source_policy'] == 'initial_hf' or policy['model'] != baseline['model']
                or policy['profile'] != baseline['profile'] or policy['runtime'] != baseline['runtime']
                or policy['validation_sha256'] != baseline['validation_sha256']
                or policy['point']['scores'].keys() != baseline['point']['scores'].keys()):
            raise ValueError('Cold comparisons require the same model and validation inputs')
        before, after = baseline['rows'], policy['rows']
        for key in before:
            if before[key]['prompt'] != after[key]['prompt'] or before[key]['label'] != after[key]['label']:
                raise ValueError('Actual prompts or reference answers changed')
        paired = paired_accuracy(baseline['point']['scores'], policy['point']['scores'], seed=20261129)
        paired.pop('bonferroni_two_comparisons_p')
        source = policy['source_policy']
        results.append({'run': policy['run'], 'source_policy': source, 'seed': policy['seed'],
                        'arm': 'cispo' if '-cispo-' in source else 'reference', 'paired': paired, 'hf': policy['hf']})
        rng = random.Random(20261129)
        sampled = {}
        for label, a, b in [('correction', 0, 1), ('regression', 1, 0)]:
            eligible = sorted(key for key in before if before[key]['reward'] == a and after[key]['reward'] == b)
            if eligible:
                key = rng.choice(eligible)
                sampled[label] = {'question_id': key, 'before': before[key], 'after': after[key]}
        examples.append({'source_policy': source, 'examples': sampled})
    return {'baseline': {key: value for key, value in baseline.items() if key not in ('point', 'rows')},
            'baseline_correct': baseline['point']['correct'], 'trials': results, 'seed_summary': seed_summary(results),
            'loss_contrast': paired_seed_contrast(results),
            'new_optimizer_updates': 0, 'significance_claims': False,
            'limit': 'Common backend evaluates learned weights, not exact replay of AITER behavior. Reused development set.',
            'example_sampling': 'Fixed seed20261129, uniform within each correction/regression stratum.',
            'raw_examples': examples}


def plot(result, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
    for row in result['trials']:
        paired = row['paired']
        lo, hi = paired['paired_problem_bootstrap_95_interval']
        cispo = row['arm'] == 'cispo'
        x = row['seed']-1700+(.12 if cispo else -.12)
        ax.errorbar(x, paired['change']*100,
                    yerr=[[100*(paired['change']-lo)], [100*(hi-paired['change'])]],
                    color='#D55E00' if cispo else '#0072B2', marker='o', capsize=4,
                    label=('CISPO' if cispo else 'GRPO') if row['seed'] == 1701 else None)
    ax.axhline(0, color='black', linewidth=.8)
    seeds = sorted({row['seed'] for row in result['trials']})
    ax.set(xticks=[seed-1700 for seed in seeds], xticklabels=seeds, xlabel='Training seed',
           ylabel='Accuracy gain (percentage points)',
           title='Saved policies versus the common initial policy\n95% paired-question bootstrap intervals')
    ax.grid(axis='y', alpha=.2)
    ax.legend()
    for suffix in ('png', 'pdf'):
        fig.savefig(output/f'cold-common-gains.{suffix}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--policy', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = compare(load(args.baseline), [load(path) for path in args.policy])
    write_json(args.output/'analysis.json', result)
    plot(result, args.output)
    print(json.dumps({'baseline_correct': result['baseline_correct'], 'seed_summary': result['seed_summary']}))
