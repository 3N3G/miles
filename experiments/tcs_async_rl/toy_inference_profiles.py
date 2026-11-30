"""Declared inference profiles and the evidence required before using the4B repair."""

import datetime
import json
from pathlib import Path

from experiments.tcs_async_rl.rl_artifacts import file_sha256

COUNTDOWN_COMMON_PROFILE = {
    'sglang_attention_backend': 'triton', 'sglang_enable_deterministic_inference': True,
    'sglang_enable_fp32_lm_head': True, 'sglang_disable_radix_cache': True,
    'sglang_disable_cuda_graph': True,
    'sglang_disable_overlap_schedule': True,
}
COUNTDOWN_COMMON_RUNTIME = {'disable_aiter_greedy_sample': True, 'disable_aiter': True}
GSM_COMMON_PROFILE = {
    'sglang_attention_backend': 'triton', 'sglang_enable_deterministic_inference': True,
    'sglang_enable_fp32_lm_head': False, 'sglang_disable_radix_cache': False,
}
GSM_REFERENCE_PROFILE = {**GSM_COMMON_PROFILE, 'sglang_disable_cuda_graph': True}
GSM_REFERENCE_RUNTIME = dict(COUNTDOWN_COMMON_RUNTIME)
DEFAULT_QUALIFICATION = 'toy-cd-deterministic-qualification-v4'
REPEATABILITY_QUESTIONS = 96
MINIMUM_EXACT_TOKEN_FRACTION = .95


def qualification_passes(proof):
    return (proof['questions'] == REPEATABILITY_QUESTIONS
            and proof['published_weights_equal'] is True and not proof['score_disagreement_ids']
            and proof['exact_token_sequences']/REPEATABILITY_QUESTIONS >= MINIMUM_EXACT_TOKEN_FRACTION
            and len(proof['solved']) == 2 and 0 < proof['solved'][0] <= REPEATABILITY_QUESTIONS
            and proof['solved'][0] == proof['solved'][1])


def model_identity(model):
    return {key: value for key, value in model.items() if key != 'fresh_initialization_per_arm'}


def apply_profile(config, profile):
    for key in set(COUNTDOWN_COMMON_PROFILE) | set(GSM_COMMON_PROFILE) | set(GSM_REFERENCE_PROFILE):
        config['shared'].pop(key, None)
        config['runtime_overrides'].pop(key, None)
    config.pop('inference_runtime', None)
    for key, value in profile.items():
        config['runtime_overrides'].pop(key, None)
        config['shared'][key] = value
    if profile == COUNTDOWN_COMMON_PROFILE:
        config['inference_runtime'] = dict(COUNTDOWN_COMMON_RUNTIME)
    elif profile == GSM_REFERENCE_PROFILE:
        config['inference_runtime'] = dict(GSM_REFERENCE_RUNTIME)


def validate_observed_profile(directory, profile, runtime=None):
    parsed = json.loads((directory/'validated-native-arguments.json').read_text())['validated']
    if any(parsed.get(key) != value for key, value in profile.items()):
        raise ValueError('Native arguments differ from the declared measurement profile')
    if runtime is not None and json.loads((directory/'inference-runtime.json').read_text()) != runtime:
        raise ValueError('Container environment differs from the declared measurement runtime')
    submission = json.loads((directory/'submission.json').read_text())
    submitted = datetime.datetime.fromisoformat(submission['submitted_at_utc'])
    events = [json.loads(line) for line in (directory/'events/inference_controller.jsonl').open()]
    engines = [row['server_info'] for row in events if row['type'] == 'engine_env_report'
               and datetime.datetime.fromisoformat(row['timestamp']) >= submitted]
    if not engines or any(engine.get(key.removeprefix('sglang_')) != value
                          for engine in engines for key, value in profile.items()):
        raise ValueError('Actual inference engine differs from the declared measurement profile')
    return parsed


def require_qualification(runs, model, name=DEFAULT_QUALIFICATION):
    if Path(name).name != name:
        raise ValueError('Qualification must name one recorded run directory')
    path = runs/name/'qualification.json'
    proof = json.loads(path.read_text())
    if (proof.get('passed') is not True or not qualification_passes(proof) or proof['model'] != model_identity(model)
            or proof['profile'] != COUNTDOWN_COMMON_PROFILE or proof.get('runtime') != COUNTDOWN_COMMON_RUNTIME):
        raise ValueError('The declared4B measurement repair has not qualified for this model')
    return {'run': name, 'sha256': file_sha256(path)}


def verify_stochastic_ready(config, runs):
    validation = config.get('stochastic_validation')
    if validation is None:
        return
    from experiments.tcs_async_rl.countdown_sampled_protocol import PROFILE, verify

    if validation.get('profile') == PROFILE:
        verify(config)
        return
    if validation.get('profile') != 'det-fp32':
        raise ValueError('Legacy unqualified Countdown stochastic inputs were superseded. Stage the qualified common profile.')
    proof = require_qualification(runs, config['model'], validation['qualification']['run'])
    if proof != validation['qualification']:
        raise ValueError('Prepared stochastic inputs reference a different qualification proof')
    if (any(config['shared'].get(key) != value or key in config['runtime_overrides']
            for key, value in COUNTDOWN_COMMON_PROFILE.items())
            or config.get('inference_runtime') != COUNTDOWN_COMMON_RUNTIME):
        raise ValueError('Prepared inference settings differ from the qualified common profile')
