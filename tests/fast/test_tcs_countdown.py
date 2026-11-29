import ast
import json
import types
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.tcs_async_rl.countdown_env import DEMONSTRATIONS, CountdownEpisode, format_input, parse_call
from experiments.tcs_async_rl.countdown_math import evaluate, reach, solving_subsets
from experiments.tcs_async_rl.countdown_artifacts import summarize_rows
from experiments.tcs_async_rl.countdown_prepare import task_key
from experiments.tcs_async_rl.gsm8k_artifacts import duplicate_fraction
from experiments.tcs_async_rl.countdown_rollout import missing_separator, turn_token_budget
from experiments.tcs_async_rl import toy_submit


class CountdownTests(unittest.TestCase):
    def test_native_qwen35_function_syntax_and_duplicate_parameter_rejection(self):
        call='<tool_call><function=check><parameter=expression>2 + 3 + 4 + 5</parameter></function></tool_call>'
        self.assertEqual(parse_call('<think>plan</think>'+call),('check',{'expression':'2 + 3 + 4 + 5'}))
        self.assertEqual(parse_call('Hypothetical '+call+'</think>'+call,thinking=True),
                         ('check',{'expression':'2 + 3 + 4 + 5'}))
        with self.assertRaisesRegex(ValueError,'finish'):parse_call(call,thinking=True)
        self.assertEqual(parse_call('<tool_call><function=give_up></function></tool_call>'),('give_up',{}))
        repeated=call.replace('</function>','<parameter=expression>6</parameter></function>')
        with self.assertRaises(ValueError):parse_call(repeated)
        with self.assertRaises(ValueError):parse_call(call+call)
        self.assertEqual(turn_token_budget({'max_output_tokens_per_turn':8192}),8192)
        for invalid in [0,-1,True,1.5]:
            with self.assertRaises(ValueError):turn_token_budget({'max_output_tokens_per_turn':invalid})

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
        self.assertAlmostEqual(episode.finish(capped=True)['reward'],-.75)
        self.assertLess(episode.finish(capped=True)['reward'],-.25-40*.002)

    def test_cap_penalty_dominates_even_forty_invalid_attempts_and_old_rewards_replay(self):
        failed=CountdownEpisode(self.task,allow_give_up=False)
        for _ in range(40):failed.step('invalid_call',{})
        capped=CountdownEpisode(self.task,allow_give_up=False)
        self.assertAlmostEqual(failed.finish()['reward'],-.73)
        self.assertLess(capped.finish(capped=True)['reward'],failed.finish()['reward'])
        old=CountdownEpisode(self.task,allow_give_up=False,reward_protocol='countdown_v3_cap_cost')
        self.assertAlmostEqual(old.finish(capped=True)['reward'],-.35)

    def test_duplicate_metric_uses_prompt_groups_and_excludes_tool_observations(self):
        rows=[{'group_index':group,'tokens':[99,*tokens],'response_length':len(tokens),'loss_mask':[1,0]}
              for group,tokens in [(0,[5,20]),(0,[5,21]),(1,[5,20]),(1,[6,20])]]
        self.assertEqual(duplicate_fraction(rows),.25)

    def test_repeated_search_counts_normalized_expressions_within_a_trajectory(self):
        episode=CountdownEpisode(self.task,allow_give_up=False)
        for expression in ['5+23+34+53','5 + 23 + 34 + 53']:
            episode.step('check',{'expression':expression})
        row={'reward':episode.finish(capped=True),'status':'truncated','loss_mask':[1],
             'response_length':1,'metadata':{'countdown_task':self.task,'countdown_transcript':episode.transcript}}
        metrics=summarize_rows([row])['metrics']
        self.assertEqual(metrics['mean_unique_valid_expressions'],1)
        self.assertEqual(metrics['mean_exact_repeated_check_fraction'],.5)

    def test_chat_boundary_is_added_once_and_native_bookkeeping_masks_it(self):
        self.assertEqual(missing_separator([7,2],eos_token_id=2,separator=[8]),[8])
        self.assertEqual(missing_separator([7,2,8],eos_token_id=2,separator=[8]),[])
        self.assertEqual(missing_separator([7,3],eos_token_id=2,separator=[8],alternate_eos_token_ids=(3,)),[2,8])
        with self.assertRaises(ValueError):missing_separator([7],eos_token_id=2,separator=[8])
        source=Path(__file__).resolve().parents[2]/'miles/rollout/generate_utils/tool_call_utils.py'
        function=next(n for n in ast.parse(source.read_text()).body
                      if isinstance(n,ast.FunctionDef) and n.name=='update_sample_with_tool_responses')
        observed=[]
        namespace={'Sample':types.SimpleNamespace,'Any':object,
                   'tokenize_tool_responses':lambda messages,tokenizer:[9],
                   'append_forced_sampling_tokens':lambda sample,tokens:observed.append(('forced',tokens)),
                   'pad_rollout_topk_logprobs':lambda sample,count:observed.append(('padding',count))}
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
        sample=types.SimpleNamespace(tokens=[7,2],response='a',response_length=1,
                                     rollout_log_probs=[-.2],loss_mask=[1],rollout_sampling_mask=object())
        namespace['update_sample_with_tool_responses'](
            sample,[{}],tokenizer=types.SimpleNamespace(decode=lambda tokens:'tool'),prefix_token_ids=[8])
        self.assertEqual(sample.tokens,[7,2,8,9])
        self.assertEqual(sample.loss_mask,[1,0,0])
        self.assertEqual(sample.rollout_log_probs,[-.2,0,0])
        self.assertEqual(observed,[('forced',[8,9]),('padding',2)])

    def test_gpu_reservations_count_live_own_trials_and_exclude_other_sessions(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for trial,session,job in [('toy-a','ours','1'),('toy-b','ours','2'),('toy-c','other','3')]:
                p=root/trial;p.mkdir();(p/'submission.json').write_text(json.dumps(
                    {'session_uuid':session,'job_id':job,'physical_gpus':1}))
            with patch.object(toy_submit,'RUNS',root),patch.object(toy_submit,'remote',return_value='1|RUNNING\n2|PENDING\n3|RUNNING\n999|RUNNING\n'):
                self.assertEqual(toy_submit.reserved_gpus('ours'),2)

    def test_tools_and_labels_do_not_leak_hidden_solvability(self):
        for allow in (False,True):
            first = format_input(self.task, allow_give_up=allow, split='train')
            second = format_input({**self.task,'subsets':0,'band':'impossible'},
                                  allow_give_up=allow, split='train')
            self.assertEqual(first['messages'], second['messages'])
            self.assertEqual(first['tools'], second['tools'])
            self.assertEqual([t['function']['name'] for t in first['tools']],
                             ['check','give_up'] if allow else ['check'])

    def test_positive_demos_have_valid_four_card_solutions_and_brief_planning(self):
        for demo in DEMONSTRATIONS:
            self.assertEqual(evaluate(demo['expression'],demo['task']['numbers'])[:2],
                             (int(demo['task']['target']),None))
            self.assertTrue(demo['reasoning'])
            self.assertLess(len(demo['reasoning'].split()),100)
        formatted=format_input(self.task,allow_give_up=True,split='train')
        calls=[m for m in formatted['messages'] if m['role']=='assistant']
        self.assertEqual(len(calls),len(DEMONSTRATIONS))
        self.assertTrue(all(m['content'] and len(m['tool_calls'])==1 for m in calls))
        self.assertIn(str(self.task['target']),formatted['messages'][-1]['content'])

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
