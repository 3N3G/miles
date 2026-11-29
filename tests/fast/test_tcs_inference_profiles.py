import json
import tempfile
import unittest
from pathlib import Path

from experiments.tcs_async_rl.toy_inference_profiles import (
    COUNTDOWN_COMMON_PROFILE, COUNTDOWN_COMMON_RUNTIME, DEFAULT_QUALIFICATION, apply_profile, require_qualification,
    verify_stochastic_ready,
)


class InferenceProfileTests(unittest.TestCase):
    def test_profile_has_one_owner_even_when_source_shared_and_overrides_conflict(self):
        config = {'shared': {'sglang_enable_fp32_lm_head': False},
                  'runtime_overrides': {'sglang_enable_fp32_lm_head': False}}
        apply_profile(config, COUNTDOWN_COMMON_PROFILE)
        self.assertEqual(config['shared']['sglang_enable_fp32_lm_head'], True)
        self.assertNotIn('sglang_enable_fp32_lm_head', config['runtime_overrides'])

    def test_unqualified_mutated_and_wrong_model_proofs_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            runs = Path(temporary)
            path = runs/DEFAULT_QUALIFICATION/'qualification.json'
            path.parent.mkdir()
            model = {'repo_id': 'pinned', 'revision': 'one', 'fresh_initialization_per_arm': False}
            proof = {'passed': True, 'model': {'repo_id': 'pinned', 'revision': 'one'},
                     'profile': COUNTDOWN_COMMON_PROFILE, 'runtime': COUNTDOWN_COMMON_RUNTIME,
                     'questions': 96, 'published_weights_equal': True,
                     'score_disagreement_ids': [], 'exact_token_sequences': 96, 'solved': [40, 40]}
            path.write_text(json.dumps(proof))
            receipt = require_qualification(runs, model)
            config = {'model': model, 'shared': {}, 'runtime_overrides': {},
                      'stochastic_validation': {'profile': 'det-fp32', 'qualification': receipt}}
            apply_profile(config, COUNTDOWN_COMMON_PROFILE)
            verify_stochastic_ready(config, runs)
            config['shared']['sglang_disable_cuda_graph'] = False
            with self.assertRaises(ValueError): verify_stochastic_ready(config, runs)
            apply_profile(config, COUNTDOWN_COMMON_PROFILE)
            with self.assertRaises(ValueError): require_qualification(runs, {**model, 'revision': 'other'})
            with self.assertRaises(ValueError):
                verify_stochastic_ready({'stochastic_validation': {'profile': 'native'}}, runs)
            proof['note'] = 'different immutable bytes'
            path.write_text(json.dumps(proof))
            with self.assertRaises(ValueError): verify_stochastic_ready(config, runs)
            proof['score_disagreement_ids'] = ['one-changed-outcome']
            path.write_text(json.dumps(proof))
            with self.assertRaises(ValueError): require_qualification(runs, model)
