"""Snapshot all completed first-engine measurements without selecting a policy."""

import argparse
import datetime
import json
import shutil
import statistics
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.countdown_sampled_analysis import METRICS, load, portable_policy
from experiments.tcs_async_rl.countdown_sampled_prepare import ROOT, RUNS
from experiments.tcs_async_rl.countdown_sampled_statistics import paired_question_interval
from experiments.tcs_async_rl.gsm8k_artifacts import write_json


def plot(comparisons, directory):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.5), layout='constrained')
    for index, row in enumerate(comparisons):
        value = row['comparisons']['solvable_success']
        lo, hi = value['paired_question_bootstrap_95_interval']
        x = value['change']
        ax.errorbar(100*x, index, xerr=[[100*(x-lo)], [100*(hi-x)]], marker='o', capsize=4,
                    color='#D55E00' if '-cispo-' in row['source_policy'] else '#0072B2')
    ax.axvline(0, color='black', linewidth=.8)
    ax.set(yticks=range(len(comparisons)), yticklabels=[r['source_policy'].removeprefix('toy-cd-4b-').rsplit('-s1701-',1)[0]
           for r in comparisons], xlabel='First-start sampled solve-rate gain (percentage points)',
           title='INTERIM: one engine start, two answers per question\n95% paired-question intervals; no restart or training-seed uncertainty')
    ax.grid(axis='x', alpha=.2)
    for extension in ('png','pdf'):
        fig.savefig(directory/f'first-start-gains.{extension}', dpi=180)
    plt.close(fig)


def snapshot(manifest, output):
    entries = json.loads(manifest.read_text())['development']
    blocks = []
    for entry in entries:
        directory = RUNS/entry['name']
        if (entry['restart'] == 0 and (directory/'toy-inference-finalization.json').exists()
                and (directory/'final-publication.json').exists()):
            blocks.append(load(directory))
    if not blocks:
        raise ValueError('No fully verified first-engine measurements')
    baselines = {b['allow_give_up']: b for b in blocks if b['source_policy'] == 'initial_hf'}
    comparisons, policies = [], []
    for block in blocks:
        if block['source_policy'] != 'initial_hf':
            before = baselines[block['allow_give_up']]
            if before['input_signatures'] != block['input_signatures']:
                raise ValueError('Initial and trained policies have different actual prompts')
            comparisons.append({'source_policy': block['source_policy'],
                                'comparisons': {name: paired_question_interval(before['metrics'][name], block['metrics'][name])
                                                for name, _, _ in METRICS}})
        policies.append(portable_policy({'source_policy': block['source_policy'], 'allow_give_up': block['allow_give_up'],
                         'condition': block['condition'], 'evaluation_set': block['evaluation_set'],
                         'blocks': [block], 'metrics': {name: {0: values} for name, values in block['metrics'].items()}}))
    output.mkdir(exist_ok=False)
    write_json(output/'analysis.json', {'captured_at_utc': datetime.datetime.now(datetime.UTC).isoformat(),
               'source_commit': subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
               'policies': policies, 'comparisons': comparisons, 'interim_first_engine_block': True,
               'selection_made': False, 'significance_claims': False, 'protected_inference_started': False,
               'completion_rule_unchanged': 'Finish all eight trained policies and both baselines, with three starts and two primary answers/question/start.'})
    for block in blocks:
        source = RUNS/block['run']/'uniform-primary-success-review.json'
        if source.exists():
            target = output/'examples'/block['run']
            target.mkdir(parents=True)
            shutil.copyfile(source, target/source.name)
    plot(comparisons, output)
    for row in comparisons:
        print(row['source_policy'],json.dumps(row['comparisons']['solvable_success']),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'countdown_sampled_jobs_20261130_v3.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    snapshot(args.manifest, args.output)
