"""Publish fixed-policy sampled measurements with evaluation-block coordinates."""

import argparse
import importlib.metadata
import json
import math
import time
from pathlib import Path

from experiments.tcs_async_rl.countdown_sampled_prepare import RUNS
from experiments.tcs_async_rl.countdown_sampled_protocol import REPLICAS, RESTARTS
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256

SECTIONS = {'solvable_success': 'Success', 'shaped_return': 'Return', 'cap_fraction': 'Caps',
            'response_tokens': 'Length', 'correct_give_up': 'Give-up/correct',
            'false_give_up': 'Give-up/false', 'tool_calls': 'Tools/calls', 'invalid_calls': 'Tools/invalid'}


def training_setups(policies):
    exact, summaries = {}, {}
    sources = sorted({p['source_policy'] for p in policies if p['source_policy'] != 'initial_hf'})
    for source in sources:
        directory = RUNS/source
        config = json.loads((directory/'approved-config.json').read_text())
        submission = json.loads((directory/'submission.json').read_text())
        final = json.loads((directory/'toy-finalization.json').read_text())
        parsed = json.loads((directory/'validated-native-arguments.json').read_text())['validated']
        exact[source] = config
        summaries[source] = {'optimizer_updates': final['optimizer_updates'], 'seed': config['seed'],
                              'source_commit': submission['source_commit'],
                              'arm': next(arm for arm in config['arms'] if arm['id'] == submission['arm']),
                              'shared_hyperparameters': config['shared'],
                              'grpo_std_normalization': parsed['grpo_std_normalization'],
                              'use_dynamic_batch_size': parsed['use_dynamic_batch_size'],
                              'max_tokens_per_gpu': parsed['max_tokens_per_gpu'],
                              'physical_gpus': config['allocation']['physical_gpus'],
                              'allocated_gpu_elapsed': final['scheduler']['elapsed']}
    return exact, summaries


def verify(directory, pending):
    import wandb

    for attempt in range(30):
        remote = wandb.Api().run(pending['run_path'])
        history = [r for r in remote.scan_history(use_cache=False) if 'evaluation/block' in r]
        summary = dict(remote.summary)
        metrics = pending['metrics']
        files = {f.name: f.size for f in remote.files()}
        expected_blocks = pending.get('expected_blocks', list(range(RESTARTS)))
        delivered = checked_history(history, pending['expected_history'])
        if (remote.state == 'finished' and delivered == expected_blocks
                and all(k in summary and math.isclose(summary[k], v, abs_tol=1e-8) for k, v in metrics.items())
                and all(files.get(k) == v for k, v in pending['expected_file_sizes'].items())
                and remote.config.get('analysis_sha256') == pending['analysis_sha256']):
            result = {'url': remote.url, 'verified': True, 'evaluation_blocks': len(expected_blocks),
                      'new_optimizer_updates': 0,
                      'verified_scalars': len(metrics)+sum(len(r) for r in pending['expected_history']),
                      'verified_files': len(pending['expected_file_sizes']),
                      'analysis_sha256': pending['analysis_sha256']}
            write_json(directory/'wandb-evaluation-receipt.json', result)
            return result
        if attempt < 29:
            time.sleep(3)
    raise RuntimeError('Fixed-policy W&B publication has not passed exact numeric readback')


def evaluation_rows(policies, blocks):
    rows = []
    for block in blocks:
        row = {'evaluation/block': block}
        for policy in policies:
            label = policy['source_policy'].removeprefix('toy-cd-4b-').rsplit('-s1701-', 1)[0]
            if label == 'initial_hf':
                label += '-giveup' if policy['allow_give_up'] else '-check'
            for metric, by_block in policy['metrics'].items():
                scores = by_block[str(block)]
                row[SECTIONS[metric]+'/'+label] = sum(scores.values())/len(scores)
        rows.append(row)
    return rows


def checked_history(history, expected):
    planned = {row['evaluation/block']: row for row in expected}
    delivered = []
    for row in history:
        block = row['evaluation/block']
        if block in delivered or block not in planned:
            raise ValueError('Duplicated or unexpected evaluation coordinate in W&B')
        if any(k not in row or not math.isclose(row[k], v, abs_tol=1e-8) for k, v in planned[block].items()):
            raise ValueError('Existing evaluation row differs from the saved verified measurement')
        delivered.append(block)
    return delivered


def publish(directory, name, *, interim=False, recover=False):
    import wandb

    receipt = directory/'wandb-evaluation-receipt.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    pending_path = directory/'wandb-evaluation-pending.json'
    if pending_path.exists() and not recover:
        return verify(directory, json.loads(pending_path.read_text()))
    # Validate the optional image dependency before creating or changing a run.
    import PIL.Image

    for path in directory.glob('*-gains.png'):
        with PIL.Image.open(path) as rendered:
            rendered.verify()
    analysis = json.loads((directory/'analysis.json').read_text())
    policies = analysis['policies']
    if bool(analysis.get('interim_first_engine_block')) != interim:
        raise ValueError('An interim snapshot must be explicitly labeled and requested')
    expected_blocks = [0] if interim else list(range(RESTARTS))
    if any(sorted(b['restart'] for b in p['blocks']) != expected_blocks for p in policies):
        raise ValueError('Published policies must contain their declared evaluation blocks')
    metrics = {}
    for item in analysis['comparisons']:
        label = item['source_policy'].removeprefix('toy-cd-4b-').rsplit('-s1701-', 1)[0]
        for metric, value in item['comparisons'].items():
            prefix = 'comparison/'+label+'/'+metric
            metrics[prefix+'/initial'] = value['before_mean']
            metrics[prefix+'/trained'] = value['after_mean']
            metrics[prefix+'/change'] = value['change']
            interval = 'paired_question_bootstrap_95_interval' if interim else 'crossed_question_block_bootstrap_95_interval'
            lo, hi = value[interval]
            metrics[prefix+'/lower95'], metrics[prefix+'/upper95'] = lo, hi
    setup = {block['run']: json.loads((RUNS/block['run']/'approved-config.json').read_text())
             for policy in policies for block in policy['blocks']}
    write_json(directory/'exact-evaluation-configs.json', setup)
    exact, training = training_setups(policies)
    write_json(directory/'exact-original-training-configs.json', exact)
    kwargs = {'stage': 'interim_first_engine_snapshot' if interim else 'fixed_policy_sampled_evaluation',
              'training_seeds': sorted({v['seed'] for v in training.values()}),
              'source_training_setups': training,
              'evaluation_starts': len(expected_blocks), 'primary_answers_per_question_per_start': REPLICAS,
              'analysis_sha256': file_sha256(directory/'analysis.json'), 'new_optimizer_updates': 0,
              'confidence_interval': ('Paired original-question bootstrap conditional on the first engine start, 10000 resamples'
                                      if interim else 'Crossed original-question and evaluation-block bootstrap, 10000 resamples'),
              'restart_uncertainty_measured': not interim, 'interim': interim,
              'publisher_versions': {k: importlib.metadata.version(k) for k in ('wandb', 'pillow')},
              'training_seed_uncertainty_measured': False, 'paid_judge_usd': 0}
    rows = evaluation_rows(policies, expected_blocks)
    pending = {'run_path': 'geney/tcs-async-rl/'+name, 'metrics': metrics,
               'analysis_sha256': kwargs['analysis_sha256'], 'expected_blocks': expected_blocks,
               'expected_history': rows,
               'expected_file_sizes': {p.name: p.stat().st_size for p in
                    [directory/'exact-evaluation-configs.json', directory/'exact-original-training-configs.json',
                     directory/'analysis.json', *directory.glob('*-gains.png')]}}
    delivered = []
    if recover:
        remote = wandb.Api().run(pending['run_path'])
        if remote.config['analysis_sha256'] != pending['analysis_sha256']:
            raise ValueError('Cannot resume a different saved analysis')
        delivered = checked_history([r for r in remote.scan_history(use_cache=False) if 'evaluation/block' in r], rows)
    write_json(pending_path, pending)
    client = RUNS/'.wandb-clients'/name
    client.mkdir(parents=True, exist_ok=True)
    run = wandb.init(entity='geney', project='tcs-async-rl', id=name, name=name,
                     group='countdown-sampled-comparison', job_type='evaluation', config=kwargs,
                     dir=str(client), mode='online', resume='must' if recover else 'never')
    run.define_metric('evaluation/block')
    for section in sorted({value.split('/')[0] for value in SECTIONS.values()}):
        run.define_metric(section+'/*', step_metric='evaluation/block')
    for row in rows:
        if row['evaluation/block'] not in delivered:
            run.log(row)
    run.summary.update(metrics)
    for path in directory.glob('*-gains.png'):
        run.summary['plots/'+path.stem] = wandb.Image(str(path))
        run.save(str(path), base_path=str(directory), policy='now')
    run.save(str(directory/'exact-evaluation-configs.json'), base_path=str(directory), policy='now')
    run.save(str(directory/'exact-original-training-configs.json'), base_path=str(directory), policy='now')
    run.save(str(directory/'analysis.json'), base_path=str(directory), policy='now')
    run.finish()
    return verify(directory, pending)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--interim', action='store_true')
    parser.add_argument('--recover-publication', action='store_true')
    args = parser.parse_args()
    print(json.dumps(publish(args.directory, args.name, interim=args.interim, recover=args.recover_publication)))
