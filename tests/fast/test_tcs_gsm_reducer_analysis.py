import unittest

from experiments.tcs_async_rl.toy_gsm_reducer_analysis import factorial, holm, sign_permutation


class ReducerComparisonTests(unittest.TestCase):
    def test_seed_test_and_multiplicity_are_explicit(self):
        self.assertEqual(sign_permutation([1, 1, 1]), .25)
        self.assertEqual(sign_permutation([0, 0, 0]), 1)
        self.assertEqual(sign_permutation([1, -1, 0]), 1)
        for actual, expected in zip(holm([.01, .04, .03, .2]), [.04, .09, .09, .2]):
            self.assertAlmostEqual(actual, expected)

    def test_incomplete_or_duplicate_matrix_cannot_be_analyzed(self):
        with self.assertRaises(ValueError):
            factorial({}, [])
        policy = {'reducer': 'token', 'arm': 'cispo', 'seed': 1701}
        with self.assertRaises(ValueError):
            factorial({}, [policy, policy])
