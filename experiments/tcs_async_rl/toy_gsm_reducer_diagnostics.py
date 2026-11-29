"""Plot native training health separately for response and token averaging."""

import argparse
import json
import statistics
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_gsm_analysis import summarize

SEEDS = {1701, 1702, 1703}
METRICS = (
    ('entropy', 'train/full_policy_entropy', 'Policy entropy (nats/token)'),
    ('reference-kl', 'train/kl_loss', 'Reference divergence estimate (nats/token)'),
    ('rollout-kl', 'train/train_rollout_kl', 'Actor/rollout divergence estimate (nats/token)'),
    ('training-return', 'rollout/raw_reward', 'Accepted-answer numerical accuracy'),
    ('response-length', 'rollout/response_lengths', 'Mean answer length (tokens)'),
    ('cap-fraction', 'rollout/truncated_ratio', 'Accepted answers ending at the cap (fraction)'),
)


def assemble(response_analysis, token_sources):
    old = json.loads(response_analysis.read_text())
    rows = [dict(row, reducer='response') for row in old['trials']]
    rows.extend(dict(summarize(path), reducer='token') for path in token_sources)
    identities = [(row['reducer'], row['arm'], row['seed']) for row in rows]
    expected = {(reducer, arm, seed) for reducer in ('response', 'token')
                for arm in ('reference', 'cispo') for seed in SEEDS}
    if len(identities) != 12 or set(identities) != expected:
        raise ValueError('Require both reducers, both losses and three original training seeds')
    root = token_sources[0].parent
    for row in rows:
        source = root/row['trial']
        config = json.loads((source/'approved-config.json').read_text())
        actual = json.loads((source/'validated-native-arguments.json').read_text())['validated']
        per_token = row['reducer'] == 'token'
        if (config['seed'] != row['seed'] or config['shared'].get('calculate_per_token_loss', False) != per_token
                or actual['calculate_per_token_loss'] != per_token):
            raise ValueError('Frozen source identity or actual reducer differs from the native snapshot')
    return {'trials': rows, 'old_snapshot_sha256': file_sha256(response_analysis),
            'native_evaluation_qualified': False,
            'limits': ['Native greedy AITER curves do not use the qualified cold reference.',
                       'Diagnostic means use response weighting or token weighting as labelled.',
                       'Allocation includes initialization, evaluation and saving. No queued time.',
                       'Three observed training seeds. No smoothing or confidence bands.']}


def health(row):
    native = row['native']
    window = min(20, len(native))
    means = lambda points: {key: statistics.mean(point[key] for point in points if key in point)
                            for _, key, _ in METRICS}
    selected = ('train/grad_norm', 'train/num_microbatches', 'rollout/fully_async/max_staleness',
                'rollout/fully_async/token_weighted_staleness', 'train/update_direction/surrogate_gain')
    ranges = {key: [min(point[key] for point in native if key in point),
                    max(point[key] for point in native if key in point)] for key in selected}
    group_variation = lambda point: 1-point['rollout/zero_std/all_zero_percentage']-point['rollout/zero_std/all_one_percentage']
    return {'trial': row['trial'], 'reducer': row['reducer'], 'arm': row['arm'], 'seed': row['seed'],
            'updates': row['optimizer_updates'], 'allocated_seconds': row['allocated_seconds'],
            'window_updates': window, 'first_window': means(native[:window]),
            'last_window': means(native[-window:]), 'ranges': ranges,
            'accepted_answers': sum(point['rollout/num_training_samples'] for point in native),
            'first_window_varied_group_fraction': statistics.mean(map(group_variation, native[:window])),
            'last_window_varied_group_fraction': statistics.mean(map(group_variation, native[-window:])),
            'baseline_native_accuracy': row['curve'][0]['accuracy'],
            'final_native_accuracy': row['curve'][-1]['accuracy']}


def plots(result, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'reference': '#0072B2', 'cispo': '#D55E00'}
    labels = {'reference': 'GRPO', 'cispo': 'CISPO'}
    styles = {1701: '-', 1702: '--', 1703: ':'}
    for reducer in ('response', 'token'):
        rows = [row for row in result['trials'] if row['reducer'] == reducer]
        target = output/reducer
        target.mkdir()
        for name, key, ylabel in (*METRICS, ('native-accuracy-time', None, 'Native development accuracy (%)')):
            fig, ax = plt.subplots(figsize=(8.5, 5), layout='constrained')
            for row in rows:
                if key is None:
                    x = [point['elapsed_seconds']/60 for point in row['curve']]
                    y = [100*point['accuracy'] for point in row['curve']]
                else:
                    points = [point for point in row['native'] if key in point]
                    x = [point['optimizer_step']+1 for point in points]
                    y = [point[key] for point in points]
                ax.plot(x, y, color=colors[row['arm']], linestyle=styles[row['seed']], alpha=.8,
                        label=f"{labels[row['arm']]} seed {row['seed']}")
            title = ('Native AITER measurements; common cold endpoints reported separately' if key is None
                     else f'{reducer.capitalize()}-weighted diagnostic means; three training seeds'
                     if key.startswith('train/') else f'{reducer.capitalize()}-averaged loss; accepted-answer means')
            ax.set(xlabel='Allocated time (minutes, one GPU)' if key is None else 'Completed optimizer updates',
                   ylabel=ylabel, title=title)
            ax.set_ylim(bottom=0)
            if key is None:
                ax.set_ylim(0, 100)
            if name in ('training-return', 'cap-fraction'):
                ax.set_ylim(0, 1)
            ax.grid(alpha=.2)
            ax.legend(fontsize=9, ncol=2)
            for extension in ('png', 'pdf'):
                fig.savefig(target/f'{name}.{extension}', dpi=180)
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--response-analysis', type=Path, required=True)
    parser.add_argument('--token-source', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = assemble(args.response_analysis, args.token_source)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'native-training-diagnostics.json', result)
    write_json(args.output/'health-summary.json', {'trials': [health(row) for row in result['trials']],
                                                 'limits': result['limits']})
    plots(result, args.output)
