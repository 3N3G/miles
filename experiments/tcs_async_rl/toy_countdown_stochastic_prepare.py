"""Freeze secondary stochastic validation without changing the main greedy metric."""

import argparse
import copy
import json
import os
from pathlib import Path

from experiments.tcs_async_rl.countdown_env import MAX_CALLS
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_inference_profiles import (
    COUNTDOWN_COMMON_PROFILE, DEFAULT_QUALIFICATION, apply_profile, require_qualification,
)

ROOT = Path(__file__).parent
RUNS = Path('/home/ubuntu/.cache/miles/tcs-async-rl/runs')
STOCHASTIC_SEED = 20261129


def replicated_validation(rows, replicas=4):
    result = []
    for index, row in enumerate(rows):
        original = str(row['metadata']['source_row'])
        for replica in range(replicas):
            item = copy.deepcopy(row)
            item['metadata'].update(source_row=f'{original}__replica_{replica}',
                                    evaluation_question_id=original, stochastic_replica=replica,
                                    evaluation_sampling_seed=STOCHASTIC_SEED+(index*replicas+replica)*MAX_CALLS)
            result.append(item)
    return result


def prepare(name, source_run, *, initial=False, profile='native', qualification=DEFAULT_QUALIFICATION,
            protected_selection=None, replicas=2):
    source = RUNS / source_run
    config = json.loads((source / 'approved-config.json').read_text())
    assert config['benchmark'] == 'countdown'
    if profile not in ('native', 'det-fp32'):
        raise ValueError('Unknown stochastic inference profile')
    proof = require_qualification(RUNS, config['model'], qualification) if profile == 'det-fp32' else None
    allow = config['condition'] == 'mixed-giveup'
    common = RUNS / f"toy-cd-4b-{'mixed-giveup' if allow else 'mixed'}-grpo-s1701-v3"
    protected = None
    if protected_selection is None:
        with (common / 'validation.jsonl').open() as stream:
            rows = [json.loads(line) for line in stream]
        assert len(rows) == 128 and len({row['metadata']['source_row'] for row in rows}) == 128
    else:
        from experiments.tcs_async_rl.toy_countdown_protected import protected_validation

        rows, protected = protected_validation(RUNS, source_run, selection=protected_selection)
    directory, config_path = RUNS / name, ROOT / f'{name}.json'
    if directory.exists() or config_path.exists():
        raise ValueError('Stochastic screens are immutable. Choose a fresh name.')
    if not initial:
        final = json.loads((source / 'toy-finalization.json').read_text())
        if not final['coverage']['all_source_traces_covered'] or not final['wandb']['passed']:
            raise ValueError('Finalize the actual source policy before screening it')
        submission = json.loads((source / 'submission.json').read_text())
        config['evaluation_source'] = {
            'run': source_run, 'checkpoint_iteration': final['optimizer_updates']-1,
            'expected_new_optimizer_updates': 0, 'comparison': 'weights_only',
            'reason': 'Predeclared stochastic validation uses fixed original questions and independently seeded replicas.'}
        config['runtime_overrides'].update(load=submission['remote_run']+'/checkpoints',
                                            finetune=False, reset_rollout_state=True)
        config['model']['fresh_initialization_per_arm'] = False
    elif config['runtime_overrides'].get('load') or config.get('evaluation_source'):
        raise ValueError('The initial baseline must start from the pinned Hugging Face policy')
    config.update(trial=name, seed=STOCHASTIC_SEED, evaluation_only=True,
                  plan='PLAN_TOY_COUNTDOWN_STOCHASTIC_VALIDATION_20261129.md',
                  purpose='Secondary expected-return validation at the actual training sampler; zero new optimizer updates.')
    config['allocation']['jit_cache_namespace']='mi3501x-'+name
    config['shared'].update(maximum_optimizer_updates=1, seeds=[STOCHASTIC_SEED], rollout_seed=STOCHASTIC_SEED,
                            eval_temperature=1.0, eval_top_k=-1, eval_top_p=1.0, n_samples_per_eval_prompt=1)
    config['runtime_overrides']['save_interval']=1
    solvable = sum(row['metadata']['countdown_task']['subsets'] > 0 for row in rows)
    if replicas not in (2, 4):
        raise ValueError('Use the recorded two-answer protocol or its preserved four-answer version')
    config['partitions'].update(development_rows=replicas*len(rows), unique_development_questions=len(rows),
                                unique_solvable_questions=solvable, unique_impossible_questions=len(rows)-solvable,
                                independent_answers_per_question=replicas)
    config['stochastic_validation']={'source_policy': 'initial_hf' if initial else source_run,
                                     'input_source': common.name if protected is None else 'original_protected_union', 'replicas': replicas,
                                     'profile': profile, 'qualification': proof,
                                     'evaluation_set': 'development' if protected is None else 'protected',
                                     'bootstrap_unit': 'Original question IDs, restricted to solvable questions for solve rate'}
    if protected is not None:
        config['stochastic_validation']['protected_provenance'] = protected
        config['partitions'].pop('development_rows_per_band', None)
        config['partitions'].update(evaluation_split='protected', impossible_development_rows=replicas*(len(rows)-solvable))
    if profile == 'det-fp32':
        apply_profile(config, COUNTDOWN_COMMON_PROFILE)
    directory.mkdir()
    os.link(source/'train.jsonl', directory/'train.jsonl')
    # GPU preflight formats the first training row, even in an evaluation-only job.
    os.link(source/'expected-prompt.txt', directory/'expected-prompt.txt')
    (directory/'validation.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in replicated_validation(rows, replicas)))
    write_json(config_path,config)
    (directory/'approved-config.json').write_bytes(config_path.read_bytes())
    write_json(directory/'input-provenance.json',{
        'source_policy':config['stochastic_validation']['source_policy'],
        'common_validation_sha256':file_sha256(common/'validation.jsonl') if protected is None else None,
        'replicated_validation_sha256':file_sha256(directory/'validation.jsonl'),
        'replica_ids_not_added_to_model_messages':True, 'zero_new_optimizer_updates':True})
    print(name,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--source-run',required=True)
    parser.add_argument('--initial',action='store_true')
    parser.add_argument('--profile',choices=('native','det-fp32'),default='det-fp32')
    parser.add_argument('--qualification',default=DEFAULT_QUALIFICATION)
    parser.add_argument('--protected-selection',type=Path)
    parser.add_argument('--replicas',type=int,choices=(2,4),default=2)
    args=parser.parse_args()
    prepare(args.name,args.source_run,initial=args.initial,profile=args.profile,qualification=args.qualification,
            protected_selection=args.protected_selection,replicas=args.replicas)
