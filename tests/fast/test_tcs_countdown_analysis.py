import copy
import datetime
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.tcs_async_rl.toy_countdown_analysis import timed_points
from experiments.tcs_async_rl.toy_countdown_stochastic_prepare import replicated_validation
from experiments.tcs_async_rl.countdown_rollout import evaluation_turn_seed
from experiments.tcs_async_rl.toy_countdown_stochastic_analysis import paired_change
from experiments.tcs_async_rl import toy_countdown_stochastic_prepare as staging


class CountdownTimingTests(unittest.TestCase):
    def test_validation_reuse_keeps_the_training_sources_preflight_prompt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'runs/source'
            common = root/'runs/toy-cd-4b-mixed-grpo-s1701-v3'
            source.mkdir(parents=True)
            common.mkdir()
            configs = root/'configs'
            configs.mkdir()
            config = {'benchmark': 'countdown', 'condition': 'solvable', 'runtime_overrides': {},
                      'allocation': {}, 'shared': {}, 'partitions': {}}
            (source/'approved-config.json').write_text(json.dumps(config))
            (source/'train.jsonl').write_text('training-source\n')
            (source/'expected-prompt.txt').write_text('training-prompt')
            (common/'expected-prompt.txt').write_text('different-validation-source-prompt')
            (common/'validation.jsonl').write_text(''.join(json.dumps({'metadata': {'source_row': str(i),
                                                         'countdown_task': {'subsets': int(i < 96)}}})+'\n'
                                                         for i in range(128)))
            with patch.object(staging, 'ROOT', configs), patch.object(staging, 'RUNS', root/'runs'):
                staging.prepare('toy-stochastic-test', 'source', initial=True)
            self.assertEqual((root/'runs/toy-stochastic-test/expected-prompt.txt').read_text(), 'training-prompt')

    def test_uncertainty_resamples_original_questions_instead_of_replicas(self):
        result = paired_change({'q1': 0, 'q2': 0}, {'q1': 1, 'q2': 0}, resamples=1000)
        self.assertEqual(result['questions'], 2)
        self.assertEqual(result['change'], .5)
        self.assertEqual(result['paired_question_bootstrap_95_interval'], [0, 1])
        with self.assertRaises(ValueError): paired_change({'q1': 0}, {'different': 1})

    def test_replicas_keep_prompts_and_original_question_identity(self):
        row = {'messages': [{'role': 'user', 'content': 'target42'}],
               'metadata': {'source_row': 'question', 'countdown_task': {'id': 'question'}}}
        before = copy.deepcopy(row)
        result = replicated_validation([row])
        self.assertEqual(row, before)
        self.assertEqual(len({item['metadata']['source_row'] for item in result}), 4)
        self.assertTrue(all(item['messages'] == row['messages'] for item in result))
        self.assertTrue(all(item['metadata']['evaluation_question_id'] == 'question' for item in result))
        seeds = [evaluation_turn_seed(item['metadata'], turn) for item in result for turn in range(40)]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertIsNone(evaluation_turn_seed({}, 0))
        with self.assertRaises(ValueError): evaluation_turn_seed({'evaluation_sampling_seed': True}, 0)
        result[0]['messages'][0]['content'] = 'changed'
        self.assertEqual(result[1]['messages'], before['messages'])

    def setUp(self):
        self.start = datetime.datetime(2026, 11, 29, tzinfo=datetime.UTC)
        self.end = self.start + datetime.timedelta(hours=1)
        self.summaries, self.events = [], []
        for version in (0, 1):
            self.summaries.append({'optimizer_updates': version, 'answers': 3, 'correct': 1, 'accuracy': .5,
                'scores': {'right': 1, 'wrong': 0}, 'outcomes': {
                    'right': {'solvable': 1, 'solved': 1}, 'wrong': {'solvable': 1, 'solved': 0},
                    'impossible': {'solvable': 0, 'solved': 0}}, 'metrics': {'mean_shaped_return': .1}})
            self.events.append({'timestamp': (self.start + datetime.timedelta(minutes=version+1)).isoformat(),
                'metrics': {'eval/countdown': .1, 'eval/countdown/num_training_samples': 3,
                    'eval/countdown/weight_version/min': version, 'eval/countdown/weight_version/max': version,
                    'eval/countdown/weight_version/mean': version,
                    'eval/countdown/weight_version/mixed_version_ratio': 0, 'eval/step': 0}})

    def test_accuracy_denominator_excludes_impossible_but_runtime_includes_it(self):
        points = timed_points(self.summaries, self.events, self.start, self.end)
        self.assertEqual(points[0]['accuracy'], .5)
        self.assertEqual(points[-1]['elapsed_seconds'], 120)
        wrong = copy.deepcopy(self.summaries)
        wrong[0]['accuracy'] = 1/3
        with self.assertRaises(ValueError): timed_points(wrong, self.events, self.start, self.end)

    def test_mixed_weights_and_shaped_return_mismatch_are_rejected(self):
        mixed = copy.deepcopy(self.events)
        mixed[1]['metrics']['eval/countdown/weight_version/max'] = 2
        with self.assertRaises(ValueError): timed_points(self.summaries, mixed, self.start, self.end)
        wrong = copy.deepcopy(self.events)
        wrong[1]['metrics']['eval/countdown'] = .2
        with self.assertRaises(ValueError): timed_points(self.summaries, wrong, self.start, self.end)
