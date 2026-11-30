import unittest

from experiments.tcs_async_rl.countdown_sampled_statistics import paired_intervals, paired_question_interval
from experiments.tcs_async_rl.countdown_sampled_analysis import verify_complete_suite
from experiments.tcs_async_rl.countdown_sampled_prepare import SOURCES


class SampledIntervalTests(unittest.TestCase):
    def test_interim_question_interval_keeps_pairing_and_is_labeled_incomplete(self):
        value = paired_question_interval({'a': 0., 'b': .5}, {'a': .5, 'b': 1.}, resamples=1000)
        self.assertEqual(value['paired_question_bootstrap_95_interval'], [.5, .5])
        self.assertEqual(value['evaluation_blocks'], 1)
        self.assertFalse(value['restart_uncertainty_measured'])
        self.assertTrue(value['interim_conditional_on_first_engine_block'])
        with self.assertRaises(ValueError):
            paired_question_interval({'a': 0.}, {'b': 1.})
        with self.assertRaises(ValueError):
            paired_question_interval({'a': float('nan')}, {'a': 1.})

    def blocks(self, values):
        return {r: dict(enumerate(row)) for r, row in enumerate(values)}

    def test_constant_paired_gain_is_exact_and_reproducible(self):
        before = self.blocks([[0, 0, 0]]*3)
        after = self.blocks([[.5, .5, .5]]*3)
        result = paired_intervals(before, after, resamples=1000)
        self.assertEqual(result['change'], .5)
        self.assertEqual(result['paired_question_bootstrap_95_interval'], [.5, .5])
        self.assertEqual(result['crossed_question_block_bootstrap_95_interval'], [.5, .5])
        self.assertFalse(result['training_seed_uncertainty_measured'])
        self.assertEqual(result, paired_intervals(before, after, resamples=1000))

    def test_engine_block_uncertainty_survives_identical_questions(self):
        before = self.blocks([[0, 0]]*3)
        after = self.blocks([[1, 1], [0, 0], [0, 0]])
        result = paired_intervals(before, after, resamples=1000)
        self.assertAlmostEqual(result['change'], 1/3)
        self.assertEqual(result['paired_question_bootstrap_95_interval'], [1/3, 1/3])
        self.assertEqual(result['crossed_question_block_bootstrap_95_interval'], [0., 1.])
        self.assertEqual(result['questions'], 2)
        self.assertEqual(result['evaluation_blocks'], 3)

    def test_mismatched_questions_missing_blocks_and_nonfinite_are_rejected(self):
        before = self.blocks([[0, 0]]*3)
        after = self.blocks([[0, 0]]*3)
        del after[2]
        with self.assertRaises(ValueError):
            paired_intervals(before, after)
        after = self.blocks([[0, 0]]*3)
        del after[0][1]
        with self.assertRaises(ValueError):
            paired_intervals(before, after)
        after = self.blocks([[0, 0]]*3)
        after[1][0] = float('nan')
        with self.assertRaises(ValueError):
            paired_intervals(before, after)

    def test_partial_development_suite_cannot_be_reported_as_complete(self):
        policies = [{'source_policy': source, 'evaluation_set': 'development'} for source in SOURCES]
        policies += [{'source_policy': 'initial_hf', 'evaluation_set': 'development'} for _ in range(2)]
        verify_complete_suite(policies)
        with self.assertRaises(ValueError):
            verify_complete_suite(policies[:-1])

    def test_protected_stage_cannot_include_additional_tuned_policies(self):
        policies = [{'source_policy': source, 'evaluation_set': 'protected'}
                    for source in [SOURCES[0], 'initial_hf']]
        verify_complete_suite(policies)
        policies.append({'source_policy': SOURCES[1], 'evaluation_set': 'protected'})
        with self.assertRaises(ValueError):
            verify_complete_suite(policies)


if __name__ == '__main__':
    unittest.main()
