import unittest

from experiments.tcs_async_rl.countdown_independent_audit import exact_value


class IndependentCountdownTests(unittest.TestCase):
    def test_unicode_spelling_and_optional_equation_do_not_change_arithmetic(self):
        cards = [5, 23, 34, 53, 54, 59, 67, 74, 90, 94]
        self.assertEqual(exact_value('54 × (5 + (59 − 23)) = 2214', cards), 2214)
        self.assertEqual(exact_value('54 * (5 + (59 - 23))', cards), 2214)

    def test_wrong_card_count_reuse_fraction_and_nonpositive_steps_fail(self):
        cards = [5, 23, 34, 53, 54, 59, 67, 74, 90, 94]
        for expression in ['54 * 41', '54 * (5 + (59 - 5))', '54 * (5 + (59 - 24))',
                           '54 + 5 / (59 - 23)', '54 * (5 + (23 - 59))']:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                exact_value(expression, cards)
