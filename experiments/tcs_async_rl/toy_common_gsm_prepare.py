"""Freeze cold GSM checkpoint confirmations without additional training."""

import argparse
import json
import os
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_inference_profiles import GSM_COMMON_PROFILE, GSM_REFERENCE_PROFILE, apply_profile

ROOT = Path(__file__).parent
RUNS = Path('/home/ubuntu/.cache/miles/tcs-async-rl/runs')


def prepare(name, source_run, *, initial=False, profile='triton', plan=None):
    source = RUNS/source_run
    config = json.loads((source/'approved-config.json').read_text())
    if config['benchmark'] != 'gsm8k' or config['model']['repo_id'] != 'Qwen/Qwen2.5-0.5B-Instruct':
        raise ValueError('This confirmation uses the qualified0.5B GSM model')
    directory, path = RUNS/name, ROOT/f'{name}.json'
    if directory.exists() or path.exists():
        raise ValueError('Confirmation inputs are immutable. Choose another name.')
    if not initial:
        final = json.loads((source/'toy-finalization.json').read_text())
        if not final['coverage']['all_source_traces_covered'] or not final['wandb']['passed']:
            raise ValueError('Require a completely finalized source policy')
        submission = json.loads((source/'submission.json').read_text())
        config['evaluation_source'] = {'run': source_run, 'checkpoint_iteration': final['optimizer_updates']-1,
                                       'expected_new_optimizer_updates': 0}
        if profile in ('triton', 'triton-reference'):
            config['evaluation_source'].update(comparison='weights_only',
                reason=f'Predeclared common {profile} confirmation of the original AITER-trained policy.')
        config['runtime_overrides'].update(load=submission['remote_run']+'/checkpoints',
                                           finetune=False, reset_rollout_state=True)
        config['model']['fresh_initialization_per_arm'] = False
    elif config['runtime_overrides'].get('load') or config.get('evaluation_source'):
        raise ValueError('Fresh reference must load the pinned Hugging Face policy')
    if plan is None:
        plan = ('PLAN_TOY_AITER_REFERENCE_REPAIR_20261129.md' if profile == 'triton-reference'
                else 'PLAN_TOY_COUNTDOWN_REPEATABILITY_REPAIR_20261129.md')
    if Path(plan).name != plan or not (ROOT/plan).is_file():
        raise ValueError('The confirmation must reference one recorded repository plan')
    config.update(trial=name, evaluation_only=True, plan=plan,
                  purpose='Cold zero-update GSM confirmation; preserve original evaluations.')
    config['allocation']['jit_cache_namespace']='mi3501x-'+name
    config['shared'].update(maximum_optimizer_updates=1, eval_interval=1)
    config['finalization_margin_seconds']=180
    config['common_gsm_confirmation']={'profile':profile, 'source_policy':'initial_hf' if initial else source_run,
                                       'new_optimizer_updates':0}
    if profile == 'triton':
        apply_profile(config, GSM_COMMON_PROFILE)
    elif profile == 'triton-reference':
        apply_profile(config, GSM_REFERENCE_PROFILE)
    elif profile != 'source':
        raise ValueError('Unknown cold confirmation profile')
    directory.mkdir()
    for filename in ('train.jsonl','validation.jsonl','expected-prompt.txt'):
        os.link(source/filename,directory/filename)
    write_json(path,config)
    (directory/'approved-config.json').write_bytes(path.read_bytes())
    write_json(directory/'input-provenance.json',{'source_run':source_run, 'profile':profile,
        'files':{filename:file_sha256(directory/filename)
                 for filename in ('train.jsonl','validation.jsonl','expected-prompt.txt')}})
    print(name,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--source-run',required=True)
    parser.add_argument('--initial',action='store_true')
    parser.add_argument('--profile',choices=('source','triton','triton-reference'),default='triton')
    parser.add_argument('--plan')
    args=parser.parse_args()
    prepare(args.name,args.source_run,initial=args.initial,profile=args.profile,plan=args.plan)
