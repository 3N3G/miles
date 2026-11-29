"""Time-normalized Countdown results, with solving separate from giving up."""

import argparse
import datetime
import json
import math
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.gsm8k_time_comparison import allocation_clock
from experiments.tcs_async_rl.native_metrics import read_native_metrics


def timed_points(summaries, events, start, end):
    native = {}
    for event in events:
        metrics = event.get('metrics', {})
        if 'eval/countdown' not in metrics:
            continue
        version = metrics['eval/countdown/weight_version/min']
        if version != int(version) or version in native:
            raise ValueError('Duplicated or nonintegral Countdown evaluation version')
        if (metrics['eval/countdown/weight_version/max'] != version
                or metrics['eval/countdown/weight_version/mean'] != version
                or metrics['eval/countdown/weight_version/mixed_version_ratio'] != 0
                or metrics['eval/step'] != (version - 1 if version else 0)):
            raise ValueError('Mixed weights or incorrect optimizer coordinate')
        native[version] = event
    if set(native) != {row['optimizer_updates'] for row in summaries}:
        raise ValueError('Portable and native Countdown evaluation versions differ')
    points, question_ids = [], None
    for row in sorted(summaries, key=lambda row: row['optimizer_updates']):
        event = native[row['optimizer_updates']]
        metrics = event['metrics']
        stamp = datetime.datetime.fromisoformat(event['timestamp'].replace('Z', '+00:00'))
        outcomes, scores = row['outcomes'], row['scores']
        solvable = {key: outcome['solved'] for key, outcome in outcomes.items() if outcome['solvable']}
        if (not scores or scores != solvable or row['correct'] != sum(scores.values())
                or row['accuracy'] != row['correct'] / len(scores)
                or len(outcomes) != row['answers']
                or metrics['eval/countdown/num_training_samples'] != row['answers']
                or not math.isclose(metrics['eval/countdown'], row['metrics']['mean_shaped_return'], abs_tol=1e-7)
                or stamp.tzinfo is None or not start <= stamp <= end):
            raise ValueError('Native timing, shaped return, or solvable-only accuracy disagrees')
        if question_ids is not None and scores.keys() != question_ids:
            raise ValueError('Solvable evaluation question IDs changed')
        question_ids = scores.keys()
        points.append({**{key: value for key, value in row.items() if key not in ('scores', 'outcomes')},
                       'elapsed_seconds': (stamp - start).total_seconds(),
                       'evaluation_completed_utc': stamp.isoformat()})
    if not points or points[0]['optimizer_updates'] != 0:
        raise ValueError('Missing initial Countdown evaluation')
    if any(b['elapsed_seconds'] <= a['elapsed_seconds'] for a, b in zip(points, points[1:])):
        raise ValueError('Countdown evaluation times do not increase')
    return points


def summarize(directory):
    frozen = json.loads((directory / 'toy-finalization.json').read_text())
    config = json.loads((directory / 'approved-config.json').read_text())
    if (config['benchmark'] != 'countdown' or not frozen['coverage']['all_source_traces_covered']
            or not frozen['wandb']['passed'] or not frozen.get('countdown_audits')):
        raise ValueError('Require a finalized, audited Countdown training run')
    start, end, seconds = allocation_clock(frozen['scheduler'], 'America/Chicago')
    events = [json.loads(line) for line in (directory / 'events/rollout_executor.jsonl').open()]
    summaries = [json.loads(path.read_text()) for path in (directory / 'evaluations').glob('*.json')]
    points = timed_points(summaries, events, start, end)
    if points[-1]['optimizer_updates'] != frozen['optimizer_updates']:
        raise ValueError('Timed evaluation omits the final checkpoint')
    resolved = json.loads((directory / 'resolved-config.json').read_text())
    validated = json.loads((directory / 'validated-native-arguments.json').read_text())['validated']
    return {'trial': directory.name, 'condition': config['condition'], 'arm': resolved['arm'],
            'seed': config['seed'], 'standardized': validated['grpo_std_normalization'],
            'allocated_seconds': seconds, 'optimizer_updates': frozen['optimizer_updates'],
            'curve': points, 'paired': frozen['paired'], 'countdown_audits': frozen['countdown_audits'],
            'native': read_native_metrics(directory, allow_pending=True, require_publication=True),
            'hf': json.loads((directory / 'final-publication.json').read_text()), 'wandb': frozen['wandb']['url']}


def plots(rows, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'reference': '#0072B2', 'cispo': '#D55E00'}
    names = {'reference': 'GRPO', 'cispo': 'CISPO'}
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    for condition in sorted({row['condition'] for row in rows}):
        selected = [row for row in rows if row['condition'] == condition and not row['standardized']]
        for metric, ylabel in [('accuracy', 'Solvable development solve rate (%)'),
                               ('budget_exhausted_fraction', 'Development budget exhaustion (%)'),
                               ('mean_assistant_tokens', 'Generated assistant tokens per answer'),
                               ('mean_shaped_return', 'Mean shaped development return')]:
            if not selected:
                continue
            fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
            for row in selected:
                x = [point['elapsed_seconds'] / 60 for point in row['curve']]
                y = [point['accuracy'] if metric == 'accuracy' else point['metrics'][metric]
                     for point in row['curve']]
                scale = 1 if metric in ('mean_assistant_tokens', 'mean_shaped_return') else 100
                ax.plot(x, [value * scale for value in y], color=colors[row['arm']], marker='.',
                        label=names[row['arm']] + f" (seed{row['seed']})")
            ax.set(xlabel='Allocated GPU time (minutes, one GPU)', ylabel=ylabel)
            if metric == 'mean_shaped_return':
                ax.set_ylim(-1.5, 1.05)
            else:
                ax.set_ylim(bottom=0, top=None if metric == 'mean_assistant_tokens' else 100)
            ax.grid(alpha=.2)
            ax.legend()
            for suffix in ('png', 'pdf'):
                fig.savefig(output / f'{condition}-{metric}.{suffix}', dpi=180)
            plt.close(fig)
    giveup = [row for row in rows if row['condition'] == 'mixed-giveup' and not row['standardized']]
    if giveup:
        fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
        for row in giveup:
            for metric, style, label in [('impossible_give_up_rate', '-', 'correct give-up'),
                                         ('false_give_up_rate', '--', 'false give-up')]:
                ax.plot([point['elapsed_seconds'] / 60 for point in row['curve']],
                        [point['metrics'][metric] * 100 for point in row['curve']],
                        color=colors[row['arm']], linestyle=style, marker='.',
                        label=names[row['arm']] + ': ' + label)
        ax.set(xlabel='Allocated GPU time (minutes, one GPU)', ylabel='Development give-up rate (%)', ylim=(0, 100))
        ax.grid(alpha=.2)
        ax.legend()
        for suffix in ('png', 'pdf'):
            fig.savefig(output / f'mixed-giveup-correct-and-false.{suffix}', dpi=180)
        plt.close(fig)
    for arm in sorted({row['arm'] for row in rows}):
        selected = [row for row in rows if row['condition'] == 'solvable' and row['arm'] == arm]
        if {row['standardized'] for row in selected} != {True, False}:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
        for row in selected:
            ax.plot([point['elapsed_seconds'] / 60 for point in row['curve']],
                    [point['accuracy'] * 100 for point in row['curve']], color=colors[arm],
                    linestyle='--' if row['standardized'] else '-', marker='.',
                    label='With group std division' if row['standardized'] else 'Without group std division')
        ax.set(xlabel='Allocated GPU time (minutes, one GPU)', ylabel='Solvable development solve rate (%)',
               ylim=(0, 100), title=names[arm])
        ax.grid(alpha=.2)
        ax.legend()
        for suffix in ('png', 'pdf'):
            fig.savefig(output / f'{arm}-standardization-accuracy.{suffix}', dpi=180)
        plt.close(fig)


def plot_training_health(rows, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    metrics = [
        ('train/full_policy_entropy', 'Full policy entropy (nats/token)', 1),
        ('train/kl_loss', 'Reference KL estimate (nats/token)', 1),
        ('train/train_rollout_kl', 'Actor/rollout mismatch estimate (nats/token)', 1),
        ('rollout/countdown/solvable_solve_rate', 'Accepted training solvable success (%)', 100),
    ]
    for condition in sorted({row['condition'] for row in rows}):
        for metric, ylabel, scale in metrics:
            fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
            for row in rows:
                if row['condition'] != condition:
                    continue
                points = [point for point in row['native'] if metric in point]
                cispo = row['arm'] == 'cispo'
                name = 'CISPO' if cispo else 'GRPO'
                normalization = ', group std division' if row['standardized'] else ', no std division'
                ax.plot([point['optimizer_step']+1 for point in points],
                        [scale*point[metric] for point in points],
                        color='#D55E00' if cispo else '#0072B2',
                        linestyle='--' if row['standardized'] else '-', marker='.',
                        label=name+normalization)
            ax.set(xlabel='Completed optimizer updates', ylabel=ylabel,
                   title=f'{condition}: one training seed per policy')
            ax.set_ylim(bottom=0, top=100 if scale == 100 else None)
            ax.grid(alpha=.2)
            ax.legend()
            filename = metric.replace('/', '-')
            for suffix in ('png', 'pdf'):
                fig.savefig(output/f'{condition}-{filename}.{suffix}', dpi=180)
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [summarize(directory) for directory in args.directory]
    write_json(args.output / 'analysis.json', {'trials': rows, 'significance_claims': False,
               'uncertainty': 'Paired development-question intervals. Single training seed per condition.'})
    plots(rows, args.output)
    plot_training_health(rows, args.output)
    print(json.dumps([{key: row[key] for key in ('trial', 'optimizer_updates', 'paired')} for row in rows]))
