"""Freeze the approved six Countdown conditions after software qualification."""

import argparse
import copy
import json
import random
from pathlib import Path

from experiments.tcs_async_rl.countdown_env import format_input
from experiments.tcs_async_rl.countdown_prepare import task_key
from experiments.tcs_async_rl.countdown_rollout import generation_limits
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_prepare_run import render_prompt

ROOT = Path(__file__).parent
RUNS = Path('/home/ubuntu/.cache/miles/tcs-async-rl/runs')


def read_rows(path):
    return [json.loads(line) for line in path.open()]


def development_selection(source, probe):
    selected = [row['metadata']['countdown_task'] for row in read_rows(probe / 'validation.jsonl')]
    used = {row['id'] for row in selected}
    candidates = read_rows(source / 'development-solvable.jsonl')
    rng = random.Random(20261129)
    for band in sorted({row['band'] for row in candidates}):
        selected += rng.sample([row for row in candidates if row['band'] == band and row['id'] not in used], 8)
    impossible = [row for row in read_rows(source / 'development-mixed.jsonl') if not row['subsets']]
    return selected, rng.sample(impossible, 32)


def prepare(turn_tokens, qualification, version):
    source = RUNS / 'toy-countdown-data-v2'
    probe = RUNS / 'toy-cd-qwen35-4b-probe-v2'
    template = json.loads((ROOT / f'{qualification}.json').read_text())
    qualified_source = json.loads((RUNS / qualification / 'submission.json').read_text())
    tokenizer = json.loads(Path('/home/ubuntu/.cache/miles/tcs-v3-recon/qwen35-4b-tokenizer/tokenizer_config.json').read_text())
    solvable, impossible = development_selection(source, probe)
    assert len(solvable) == 96 and len(impossible) == 32
    selection = {'seed': 20261129, 'source_preparation_sha256': file_sha256(source / 'preparation.json'),
                 'solvable_ids': [row['id'] for row in solvable],
                 'impossible_ids': [row['id'] for row in impossible],
                 'includes_original_probe_questions': 64, 'protected_model_evaluation_reads': 0}
    for condition in ('solvable', 'mixed', 'mixed-giveup'):
        mixed, allow = condition != 'solvable', condition == 'mixed-giveup'
        train = read_rows(source / ('train-mixed.jsonl' if mixed else 'train-solvable.jsonl'))
        development = solvable + impossible if mixed else solvable
        assert len({row['id'] for row in train}) == len(train)
        assert not ({row['id'] for row in train} & {row['id'] for row in development})
        assert not ({task_key(row) for row in train} & {task_key(row) for row in development})
        for loss in ('grpo', 'cispo'):
            name = f'toy-cd-4b-{condition}-{loss}-s1701-v{version}'
            directory, config_path = RUNS / name, ROOT / f'{name}.json'
            if directory.exists() or config_path.exists():
                raise ValueError('Preserve existing inputs and choose a new name')
            directory.mkdir()
            config = copy.deepcopy(template)
            config.update(trial=name, condition=condition, purpose='Two-hour fresh Countdown condition screen',
                          plan='PLAN_TOY_COUNTDOWN_COST_SCALING_20261129.md', evaluation_only=False)
            config['allocation']['jit_cache_namespace'] = 'mi3501x-' + name
            config['qualification_prerequisite'] = {
                'run': qualified_source['trial'], 'source_commit': qualified_source['source_commit'],
                'optimizer_updates': 4}
            config['shared'].update(maximum_optimizer_updates=400, eval_interval=5)
            config['runtime_overrides']['save_interval'] = 5
            config['runtime_overrides']['disable_grpo_std_normalization'] = True
            config['finalization_margin_seconds'] = 300
            config['generation_limits'] = generation_limits(max_turn_tokens=turn_tokens)
            config['data']['condition'] = condition
            config['partitions'].update(train_rows=len(train), development_rows=len(development),
                                        development_rows_per_band=24, impossible_development_rows=32 if mixed else 0)
            for arm in config['arms']:
                arm.update(rollout_batch_size=8, n_samples_per_prompt=8, global_batch_size=64,
                           async_max_concurrent_samples=64)
            for split, rows in (('train', train), ('validation', development)):
                formatted = [format_input(row, allow_give_up=allow, split=split, plan_before_call=False) for row in rows]
                for row in formatted:
                    row['metadata'].update(thinking_enabled=True, max_output_tokens_per_turn=turn_tokens)
                (directory / f'{split}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in formatted))
            example = json.loads((directory / 'train.jsonl').open().readline())
            (directory / 'expected-prompt.txt').write_text(render_prompt(example, tokenizer))
            write_json(config_path, config)
            (directory / 'approved-config.json').write_bytes(config_path.read_bytes())
            write_json(directory / 'development-selection.json', selection)
            write_json(directory / 'input-provenance.json', {
                'source_directory': str(source), 'selection': selection,
                'files': {n: file_sha256(directory / n) for n in ('train.jsonl', 'validation.jsonl', 'expected-prompt.txt')}})
            print(name, flush=True)
            if condition == 'solvable':
                prepare_standardized_control(directory, config)


def prepare_standardized_control(source, main_config):
    config = copy.deepcopy(main_config)
    name = source.name.replace('-solvable-', '-solvable-std-')
    directory, config_path = RUNS / name, ROOT / f'{name}.json'
    if directory.exists() or config_path.exists():
        raise ValueError('Control already exists')
    directory.mkdir()
    config['trial'] = name
    config['purpose'] = 'Matched default-standardization control for the solvable main condition'
    config['allocation']['jit_cache_namespace'] = 'mi3501x-' + name
    config['runtime_overrides'].pop('disable_grpo_std_normalization')
    for filename in ('train.jsonl', 'validation.jsonl', 'expected-prompt.txt', 'development-selection.json'):
        (directory / filename).write_bytes((source / filename).read_bytes())
    write_json(config_path, config)
    (directory / 'approved-config.json').write_bytes(config_path.read_bytes())
    write_json(directory / 'input-provenance.json', {
        'matched_main_condition': source.name,
        'files': {n: file_sha256(directory / n) for n in ('train.jsonl', 'validation.jsonl', 'expected-prompt.txt')}})
    print(name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--turn-tokens', type=int, choices=(8192, 16384), required=True)
    parser.add_argument('--qualification', default='toy-cd-qwen35-4b-qualification-v2')
    parser.add_argument('--version', type=int, default=2)
    args = parser.parse_args()
    prepare(args.turn_tokens, args.qualification, args.version)
