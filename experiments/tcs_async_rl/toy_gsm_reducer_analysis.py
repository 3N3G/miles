"""Compare response and token averaging with matched seeds and common cold inference."""

import argparse
import itertools
import json
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.toy_common_gsm_analysis import compare, load, plot
from experiments.tcs_async_rl.toy_countdown_stochastic_analysis import paired_change
from experiments.tcs_async_rl.toy_gsm_analysis import seed_summary

SEEDS = (1701, 1702, 1703)


def sign_permutation(values):
    observed = abs(sum(values))
    outcomes = [abs(sum(sign*value for sign, value in zip(signs, values)))
                for signs in itertools.product((-1, 1), repeat=len(values))]
    return sum(value >= observed-1e-12 for value in outcomes)/len(outcomes)


def holm(values):
    adjusted, previous = [0]*len(values), 0
    for rank, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        previous = max(previous, min(1, (len(values)-rank)*values[index]))
        adjusted[index] = previous
    return adjusted


def factorial(baseline, policies):
    indexed = {}
    for policy in policies:
        key = policy['reducer'], policy['arm'], policy['seed']
        if key in indexed:
            raise ValueError('Duplicate loss/reducer/training-seed policy')
        indexed[key] = policy
    expected = set(itertools.product(('response', 'token'), ('reference', 'cispo'), SEEDS))
    if indexed.keys() != expected:
        raise ValueError('Require all twelve planned policies across both reducers and three matched seeds')
    grouped = {reducer: compare(baseline, [indexed[reducer, arm, seed]
                                         for arm in ('reference', 'cispo') for seed in SEEDS])
               for reducer in ('response', 'token')}
    definitions = [
        ('Token minus response averaging, GRPO', ('response', 'reference'), ('token', 'reference')),
        ('Token minus response averaging, CISPO', ('response', 'cispo'), ('token', 'cispo')),
        ('CISPO minus GRPO, response averaging', ('response', 'reference'), ('response', 'cispo')),
        ('CISPO minus GRPO, token averaging', ('token', 'reference'), ('token', 'cispo')),
    ]
    contrasts = []
    for name, before_key, after_key in definitions:
        before = [indexed[*before_key, seed] for seed in SEEDS]
        after = [indexed[*after_key, seed] for seed in SEEDS]
        differences = [(b['point']['correct']-a['point']['correct'])/256 for a, b in zip(before, after)]
        summary = seed_summary([{'seed': seed, 'arm': 'contrast', 'paired': {'change': difference}}
                                for seed, difference in zip(SEEDS, differences)])['contrast']
        by_question = lambda selected: {key: sum(item['rows'][key]['reward'] for item in selected)/len(SEEDS)
                                        for key in baseline['rows']}
        questions = paired_change(by_question(before), by_question(after))
        questions['uncertainty_unit'] = 'Original questions, averaged across three observed training seeds. No unseen-seed uncertainty.'
        contrasts.append({'name': name, 'seed_summary': summary, 'question_summary': questions,
                          'seed_sign_permutation_p': sign_permutation(differences)})
    for contrast, corrected in zip(contrasts, holm([row['seed_sign_permutation_p'] for row in contrasts])):
        contrast['holm_four_contrasts_p'] = corrected
    return {'reducers': grouped, 'contrasts': contrasts, 'significance_claims': False,
            'seed_test_assumption': 'Paired seed effects have exchangeable signs under the null. Only three observed seeds.',
            'initial_reference': baseline['run'], 'baseline_correct': baseline['point']['correct'],
            'new_optimizer_updates_during_measurement': 0}


def load_policy(directory):
    policy = load(directory)
    source = directory.parent/policy['source_policy']
    config = json.loads((source/'approved-config.json').read_text())
    validated = json.loads((source/'validated-native-arguments.json').read_text())['validated']
    if policy['seed'] != config['seed']:
        raise ValueError('An inference seed must not be counted as another training replicate')
    per_token = config['shared'].get('calculate_per_token_loss', False)
    if validated['calculate_per_token_loss'] != per_token:
        raise ValueError('Actual training reduction differs from its frozen proposal')
    policy.update(reducer='token' if per_token else 'response',
                  arm='cispo' if '-cispo-' in policy['source_policy'] else 'reference')
    return policy


def plot_contrasts(result, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.8), layout='constrained')
    for index, row in enumerate(result['contrasts']):
        point = row['seed_summary']
        lo, hi = point['observed_seed_bootstrap_95_interval']
        mean = point['mean_change']
        color = ('#0072B2' if index == 0 else '#D55E00' if index == 1 else '#555555')
        ax.errorbar(100*mean, index, xerr=[[100*(mean-lo)], [100*(hi-mean)]],
                    marker='o', color=color, capsize=4)
    ax.axvline(0, color='black', linewidth=.8)
    ax.set(yticks=range(len(result['contrasts'])), yticklabels=[row['name'] for row in result['contrasts']],
           xlabel='Accuracy difference (percentage points)', title='95% bootstrap intervals over three observed paired seeds')
    ax.grid(axis='x', alpha=.2)
    for suffix in ('png', 'pdf'):
        fig.savefig(output/f'paired-reducer-contrasts.{suffix}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--policy', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = factorial(load(args.baseline), [load_policy(path) for path in args.policy])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'analysis.json', result)
    for reducer, group in result['reducers'].items():
        target = args.output/reducer
        target.mkdir()
        plot(group, target)
    plot_contrasts(result, args.output)
    print(json.dumps(result['contrasts']))
