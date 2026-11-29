import json
import unittest

from experiments.tcs_async_rl.countdown_env import CountdownEpisode, format_input, parse_call
from experiments.tcs_async_rl.countdown_math import evaluate, reach, solving_subsets
from experiments.tcs_async_rl.countdown_prepare import task_key
from experiments.tcs_async_rl.gsm8k_artifacts import duplicate_fraction


class CountdownTests(unittest.TestCase):
    def setUp(self):
        self.task = {"id": "control", "numbers": [5,23,34,53,54,59,67,74,90,94],
                     "target": "2214", "subsets": 9, "band": "b0_easy"}

    def test_exact_success_and_rejected_rule_violations(self):
        episode = CountdownEpisode(self.task, allow_give_up=True)
        self.assertIn('Correct', episode.step('check', {'expression':'54 * (5 + (59 - 23))'}))
        self.assertEqual(episode.finish()['reward'], .998)
        for expr in ('54 * (5 + (59 - 24))', '54 * (5 + (59 - 5))',
                     '54 + (5 / (59 - 23))', '54 * (5 + (23 - 59))', '54 * 41'):
            with self.subTest(expr=expr):
                self.assertIsNotNone(evaluate(expr, self.task['numbers'])[1])

    def test_give_up_is_labelled_separately_from_solving(self):
        for subsets, terminal in ((0,.25),(9,-1)):
            task = {**self.task, 'subsets':subsets}
            episode = CountdownEpisode(task, allow_give_up=True)
            episode.step('give_up', {})
            result = episode.finish()
            self.assertEqual(result['terminal_reward'], terminal)
            self.assertEqual(result['solved'], 0)
        episode = CountdownEpisode(self.task, allow_give_up=False)
        episode.step('give_up', {})
        self.assertEqual(episode.invalid, 1)
        self.assertIsNone(episode.outcome)

    def test_budget_and_invalid_costs_cannot_outscore_a_correct_answer(self):
        episode = CountdownEpisode(self.task, allow_give_up=False)
        for _ in range(40):
            episode.step('check', {'expression':'5+23+34+53'})
        self.assertEqual(episode.outcome, 'budget')
        self.assertAlmostEqual(episode.finish()['reward'], -.33)
        with self.assertRaises(RuntimeError):
            episode.step('check', {'expression':'5'})

    def test_unconditional_give_up_does_not_beat_valid_search_in_the_mixed_set(self):
        values=[]
        for subsets in (9,9,9,0):
            episode=CountdownEpisode({**self.task,'subsets':subsets},allow_give_up=True)
            episode.step('give_up',{})
            values.append(episode.finish()['reward'])
        self.assertAlmostEqual(sum(values)/4,-.6895)
        self.assertLess(sum(values)/4,-.25-40*.002)

    def test_zero_call_token_cap_is_worse_than_forty_valid_failed_checks(self):
        episode=CountdownEpisode(self.task,allow_give_up=False)
        self.assertAlmostEqual(episode.finish(capped=True)['reward'],-.35)
        self.assertLess(episode.finish(capped=True)['reward'],-.25-40*.002)

    def test_duplicate_metric_uses_prompt_groups_and_excludes_tool_observations(self):
        rows=[{'group_index':group,'tokens':[99,*tokens],'response_length':len(tokens),'loss_mask':[1,0]}
              for group,tokens in [(0,[5,20]),(0,[5,21]),(1,[5,20]),(1,[6,20])]]
        self.assertEqual(duplicate_fraction(rows),.25)

    def test_tools_and_labels_do_not_leak_hidden_solvability(self):
        for allow in (False,True):
            first = format_input(self.task, allow_give_up=allow, split='train')
            second = format_input({**self.task,'subsets':0,'band':'impossible'},
                                  allow_give_up=allow, split='train')
            self.assertEqual(first['messages'], second['messages'])
            self.assertEqual(first['tools'], second['tools'])
            self.assertEqual([t['function']['name'] for t in first['tools']],
                             ['check','give_up'] if allow else ['check'])

    def test_parser_canonical_dedup_and_exact_impossibility(self):
        text='<tool_call>'+json.dumps({'name':'check','arguments':{'expression':'5+23+34+53'}})+'</tool_call>'
        self.assertEqual(parse_call(text)[0], 'check')
        with self.assertRaises(ValueError):parse_call(text+text)
        self.assertEqual(task_key(self.task),task_key({**self.task,'numbers':list(reversed(self.task['numbers']))}))
        # All positive values over four leaves bounded by99 cannot reach10**12.
        self.assertEqual(solving_subsets(self.task['numbers'],10**12), [])
        values = reach([2,3,4,5])
        self.assertIn(14, values[15])
        self.assertNotIn(0, values[15])


if __name__ == '__main__':
    unittest.main()
