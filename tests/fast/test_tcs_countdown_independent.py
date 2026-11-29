import unittest

from experiments.tcs_async_rl.countdown_independent_audit import exact_value, verify_rows
from experiments.tcs_async_rl.toy_countdown_unsubmitted import candidates


class IndependentCountdownTests(unittest.TestCase):
    def test_generated_expression_scan_does_not_salvage_decimals_or_wrong_card_count(self):
        cards = [5, 23, 34, 53, 54, 59, 67, 74, 90, 94]
        text = 'Candidate: 54 * (5 + (59 - 23)) = 2214'
        self.assertEqual(candidates(text, cards, 2214), ['54 * (5 + (59 - 23))'])
        for text in ['Candidate: 54.0 * (5 + (59 - 23)) = 2214', '54 * 41 = 2214',
                     '54 * (5 + (59 - 24)) = 2214']:
            with self.subTest(text=text):
                self.assertEqual(candidates(text, cards, 2214), [])

    def test_recorded_solve_must_be_the_actual_model_action(self):
        expression = '54 * (5 + (59 - 23))'
        row = {'reward': {'solved': True}, 'metadata': {
            'source_row': 'fresh-task', 'thinking_enabled': True,
            'countdown_task': {'numbers': [5, 23, 34, 53, 54, 59, 67, 74, 90, 94], 'target': '2214'},
            'countdown_transcript': [{'name': 'check', 'arguments': {'expression': expression}}],
            'messages': [{'role': 'assistant', 'content': '<think>plan</think><tool_call>'
                          f'<function=check><parameter=expression>{expression}</parameter></function></tool_call>'}]}}
        self.assertEqual(verify_rows([row], trace='batch')['solves'], 1)
        row['metadata']['messages'][0]['content'] = row['metadata']['messages'][0]['content'].replace(expression, '54+5+59+23')
        with self.assertRaises(ValueError):
            verify_rows([row], trace='batch')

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
