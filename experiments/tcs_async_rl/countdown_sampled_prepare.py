"""Prepare immutable Countdown sampled comparisons from finalized fixed policies."""

import argparse
import copy
import json
import os
from pathlib import Path

from experiments.tcs_async_rl.countdown_sampled_protocol import (
    AUTHORIZATION, PRIMARY_SEED, PROFILE, PROTECTED_PRIMARY_SEED, REPLICAS, RESTARTS, STATUS,
    controls, requests, verify,
)
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_inference_profiles import COUNTDOWN_COMMON_PROFILE, apply_profile
from experiments.tcs_async_rl.toy_authorization import COUNTDOWN_SAMPLED_AUTHORIZATIONS

ROOT = Path(__file__).parent
RUNS = Path('/home/ubuntu/.cache/miles/tcs-async-rl/runs')
EVALUATION_PLAN = 'PLAN_COUNTDOWN_SAMPLED_DISK_REPAIR_20261130.md'
SOURCES = (
    'toy-cd-4b-solvable-grpo-s1701-v3', 'toy-cd-4b-solvable-cispo-s1701-v3',
    'toy-cd-4b-mixed-grpo-s1701-v3', 'toy-cd-4b-mixed-cispo-s1701-v3',
    'toy-cd-4b-mixed-giveup-grpo-s1701-v3', 'toy-cd-4b-mixed-giveup-cispo-s1701-v3',
    'toy-cd-4b-solvable-std-grpo-s1701-v5', 'toy-cd-4b-solvable-std-cispo-s1701-v5',
)


def prepare(name, source_run, restart, *, initial=False, selection=None,
            authorization_file=AUTHORIZATION, plan=EVALUATION_PLAN):
    if source_run not in SOURCES:
        raise ValueError('Use one of the eight frozen completed training policies')
    if Path(plan).name != plan or not (ROOT/plan).is_file():
        raise ValueError('Require a recorded repository plan before preparing inference')
    directory, path = RUNS/name, ROOT/f'{name}.json'
    if directory.exists() or path.exists():
        raise ValueError('Never overwrite submitted or prepared evaluation inputs')
    source = RUNS/source_run
    config = copy.deepcopy(json.loads((source/'approved-config.json').read_text()))
    final = json.loads((source/'toy-finalization.json').read_text())
    if not final['coverage']['all_source_traces_covered'] or not final['wandb']['passed']:
        raise ValueError('Require completely finalized source policies')
    allow = config['condition'] == 'mixed-giveup'
    common = RUNS/f"toy-cd-4b-{'mixed-giveup' if allow else 'mixed'}-grpo-s1701-v3"
    rows = [json.loads(line) for line in (common/'validation.jsonl').read_text().splitlines()]
    if len(rows) != 128:
        raise ValueError('Development pool must retain all128 original questions')
    control_rows = controls(rows)
    protected = None
    primary_seed_base = PRIMARY_SEED
    if selection is not None:
        from experiments.tcs_async_rl.toy_countdown_protected import protected_validation

        rows, protected = protected_validation(RUNS, source_run, selection=selection)
        primary_seed_base = PROTECTED_PRIMARY_SEED
    if not initial:
        submission = json.loads((source/'submission.json').read_text())
        config['evaluation_source'] = {
            'run': source_run, 'checkpoint_iteration': final['optimizer_updates']-1,
            'expected_new_optimizer_updates': 0, 'comparison': 'weights_only',
            'reason': 'User-approved repeated sampled measurement of the same saved parameters.'}
        config['runtime_overrides'].update(load=submission['remote_run']+'/checkpoints',
                                            finetune=False, reset_rollout_state=True)
        config['model']['fresh_initialization_per_arm'] = False
    elif config['runtime_overrides'].get('load') or config.get('evaluation_source'):
        raise ValueError('Initial baseline must load the pinned original policy')
    config.update(trial=name, seed=20261130+restart, status=STATUS, authorization_file=authorization_file,
                  plan=plan, evaluation_only=True, finalization_margin_seconds=180,
                  purpose='Repeated sampled fixed-policy evaluation; greedy text agreement is diagnostic only.')
    config['allocation']['jit_cache_namespace'] = 'mi3501x-'+name
    config['allocation']['minimum_free_disk_gib'] = 16
    config['shared'].update(maximum_optimizer_updates=1, seeds=[20261130+restart],
                            rollout_seed=20261130+restart, eval_interval=1, eval_temperature=1.,
                            eval_top_p=1., eval_top_k=-1, eval_max_response_len=16384,
                            n_samples_per_eval_prompt=1)
    config['runtime_overrides']['save_interval'] = 1
    apply_profile(config, COUNTDOWN_COMMON_PROFILE)
    config['stochastic_validation'] = {
        'source_policy': 'initial_hf' if initial else source_run, 'profile': PROFILE,
        'restart': restart, 'restarts': RESTARTS, 'replicas': REPLICAS,
        'exact_text_agreement_required': False,
        'evaluation_set': 'development' if selection is None else 'protected',
        'control_questions': len(control_rows), 'primary_questions': len(rows),
        'protected_provenance': protected}
    if selection is not None:
        config['stochastic_validation']['primary_sampling_seed_base'] = primary_seed_base
    config['partitions'].update(development_rows=REPLICAS*(len(rows)+len(control_rows)),
                                unique_primary_questions=len(rows),
                                unique_solvable_questions=sum(row['metadata']['countdown_task']['subsets']>0 for row in rows),
                                independent_primary_answers_per_engine=REPLICAS)
    verify(config)
    directory.mkdir()
    for filename in ('train.jsonl', 'expected-prompt.txt'):
        os.link(source/filename, directory/filename)
    (directory/'validation.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in
        requests(rows, control_rows, restart, primary_seed_base=primary_seed_base)))
    digest = file_sha256(directory/'validation.jsonl')
    # Identical frozen validation inputs share bytes across policy conditions.
    for other in sorted(RUNS.glob('toy-cd-sampled-*/validation.jsonl')):
        if other != directory/'validation.jsonl' and file_sha256(other) == digest:
            (directory/'validation.jsonl').unlink()
            os.link(other, directory/'validation.jsonl')
            break
    write_json(path, config)
    (directory/'approved-config.json').write_bytes(path.read_bytes())
    write_json(directory/'input-provenance.json', {
        'source_policy': config['stochastic_validation']['source_policy'],
        'source_finalization_sha256': file_sha256(source/'toy-finalization.json'),
        'common_input_sha256': file_sha256(common/'validation.jsonl'), 'validation_sha256': digest,
        'replica_metadata_outside_model_messages': True, 'zero_new_optimizer_updates': True})
    print(name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--restart', type=int, choices=range(RESTARTS), required=True)
    parser.add_argument('--initial', action='store_true')
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--authorization-file', choices=COUNTDOWN_SAMPLED_AUTHORIZATIONS, default=AUTHORIZATION)
    parser.add_argument('--plan', default=EVALUATION_PLAN)
    args = parser.parse_args()
    prepare(args.name, args.source_run, args.restart, initial=args.initial, selection=args.selection,
            authorization_file=args.authorization_file, plan=args.plan)
