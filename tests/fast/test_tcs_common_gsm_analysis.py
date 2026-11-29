import copy
import unittest

from experiments.tcs_async_rl.toy_common_gsm_analysis import compare


class CommonGsmComparisonTest(unittest.TestCase):
    def setUp(self):
        rows = {'a': {'prompt': 'question a', 'label': '2', 'reward': 0},
                'b': {'prompt': 'question b', 'label': '3', 'reward': 1}}
        self.baseline = {'source_policy': 'initial_hf', 'model': {'revision': 'pinned'},
                         'profile': {'backend': 'test'}, 'runtime': None,
                         'validation_sha256': 'inputs', 'rows': rows,
                         'point': {'scores': {'a': 0, 'b': 1}, 'correct': 1}}
        self.policy = copy.deepcopy(self.baseline)
        self.policy.update(source_policy='toy-gsm-cispo-long-s1701-v1', run='cold-policy', seed=1701, hf={})
        self.policy['rows']['a']['reward'] = 1
        self.policy['point'].update(scores={'a': 1, 'b': 1}, correct=2)

    def test_counts_and_raw_example_match_cold_gain(self):
        result = compare(self.baseline, [self.policy])
        self.assertEqual(result['trials'][0]['paired']['wrong_to_right'], 1)
        self.assertEqual(result['trials'][0]['paired']['right_to_wrong'], 0)
        self.assertEqual(result['seed_summary']['cispo']['mean_change'], .5)
        self.assertEqual(result['raw_examples'][0]['examples']['correction']['question_id'], 'a')
        self.assertEqual(result['new_optimizer_updates'], 0)

    def test_rejects_changed_inputs_even_when_ids_match(self):
        for change in ('hash', 'prompt', 'label', 'model'):
            policy = copy.deepcopy(self.policy)
            if change == 'hash': policy['validation_sha256'] = 'different'
            elif change == 'model': policy['model']['revision'] = 'different'
            else: policy['rows']['a'][change] = 'different'
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.baseline, [policy])

    def test_rejects_policy_used_as_initial_baseline(self):
        with self.assertRaises(ValueError):
            compare(self.policy, [self.policy])


if __name__ == '__main__':
    unittest.main()
