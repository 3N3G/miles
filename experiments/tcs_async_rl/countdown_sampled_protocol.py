"""Frozen sampled-evaluation rules, independent of exact greedy-text agreement."""

import copy
import random

from experiments.tcs_async_rl.countdown_env import MAX_CALLS
from experiments.tcs_async_rl.toy_authorization import COUNTDOWN_SAMPLED_AUTHORIZATIONS

STATUS = 'approved_countdown_sampled_20261130'
PROFILE = 'sampled-restarts-v1'
PLAN = 'PLAN_COUNTDOWN_SAMPLED_COMPARISON_20261130.md'
AUTHORIZATION = COUNTDOWN_SAMPLED_AUTHORIZATIONS[0]
RESTARTS = 3
REPLICAS = 2
PRIMARY_SEED = 20261130
PROTECTED_PRIMARY_SEED = PRIMARY_SEED + 10_000_000
CONTROL_SEED = 20231130


def controls(rows):
    selected = []
    rng = random.Random(20261130)
    for band in ('b0_easy', 'b1_4-7', 'b2_2-3', 'b3_1', 'impossible'):
        eligible = sorted((row for row in rows if row['metadata']['countdown_task']['band'] == band),
                          key=lambda row: str(row['metadata']['source_row']))
        selected.extend(rng.sample(eligible, 4 if band == 'impossible' else 3))
    return selected


def requests(primary, control_rows, restart, *, primary_seed_base=PRIMARY_SEED):
    if restart not in range(RESTARTS):
        raise ValueError('Require one of the three predeclared engine starts')
    if primary_seed_base not in (PRIMARY_SEED, PROTECTED_PRIMARY_SEED):
        raise ValueError('Use the declared development or protected primary seed range')
    result = []
    for component, rows in [('primary', primary), ('replay_control', control_rows)]:
        ordered = sorted(rows, key=lambda row: str(row['metadata']['source_row']))
        for index, row in enumerate(ordered):
            original = str(row['metadata']['source_row'])
            for replica in range(REPLICAS):
                item = copy.deepcopy(row)
                base = primary_seed_base+restart*1_000_000 if component == 'primary' else CONTROL_SEED
                item['metadata'].update(
                    source_row=f'{original}__{component}_e{restart}_r{replica}',
                    evaluation_question_id=original, evaluation_component=component,
                    evaluation_restart=restart, stochastic_replica=replica,
                    evaluation_sampling_seed=base+(index*REPLICAS+replica)*MAX_CALLS)
                result.append(item)
    random.Random(20261130+restart).shuffle(result)
    return result


def verify(config):
    # Imported here because the legacy profile validator dispatches to this protocol.
    from experiments.tcs_async_rl.toy_inference_profiles import COUNTDOWN_COMMON_PROFILE, COUNTDOWN_COMMON_RUNTIME

    protocol = config['stochastic_validation']
    if (protocol.get('evaluation_set') == 'protected'
            and protocol.get('primary_sampling_seed_base') != PROTECTED_PRIMARY_SEED):
        raise ValueError('Protected primary sampling must use its separate declared seed range')
    if (config['status'] != STATUS or config['authorization_file'] not in COUNTDOWN_SAMPLED_AUTHORIZATIONS
            or not config['evaluation_only'] or config['benchmark'] != 'countdown'
            or protocol['profile'] != PROFILE or protocol['restart'] not in range(RESTARTS)
            or protocol['replicas'] != REPLICAS or protocol['restarts'] != RESTARTS
            or protocol['exact_text_agreement_required'] is not False):
        raise ValueError('Configuration differs from the approved repeated-sampling protocol')
    if (config['model']['repo_id'] != 'Qwen/Qwen3.5-4B'
            or config['model']['revision'] != '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'):
        raise ValueError('The saved policy model changed')
    if (any(config['shared'].get(key) != value or key in config['runtime_overrides']
            for key, value in COUNTDOWN_COMMON_PROFILE.items())
            or config.get('inference_runtime') != COUNTDOWN_COMMON_RUNTIME):
        raise ValueError('All policies must use the same declared numerical runtime')
    for key, expected in [('eval_temperature', 1.), ('eval_top_p', 1.), ('eval_top_k', -1),
                          ('n_samples_per_eval_prompt', 1), ('eval_max_response_len', 16384)]:
        if config['shared'].get(key) != expected:
            raise ValueError(f'The fixed stochastic sampler changed: {key}')
    source = protocol['source_policy']
    if source != 'initial_hf' and (config['evaluation_source']['run'] != source
                                  or config['evaluation_source']['comparison'] != 'weights_only'):
        raise ValueError('Require exact saved-policy restoration with zero new optimization')
