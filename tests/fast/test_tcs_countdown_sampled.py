import copy
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from experiments.tcs_async_rl.countdown_sampled_protocol import (
    AUTHORIZATION, PROFILE, STATUS, controls, requests,
)
from experiments.tcs_async_rl.toy_inference_profiles import COUNTDOWN_COMMON_PROFILE, apply_profile, verify_stochastic_ready
from experiments.tcs_async_rl.gsm8k_control import resolved_args
from experiments.tcs_async_rl.toy_submit import count_reservations, reservation_after_add, reserved_budget_seconds


class SampledCountdownTests(unittest.TestCase):
    def rows(self):
        rows = []
        for band in ['b0_easy', 'b1_4-7', 'b2_2-3', 'b3_1', 'impossible']:
            for index in range(5):
                rows.append({'messages': [{'role': 'user', 'content': f'{band}/{index}'}],
                             'tools': [{'name': 'check'}], 'metadata': {
                                 'source_row': f'{band}_{index}',
                                 'countdown_task': {'band': band, 'subsets': int(band != 'impossible')}}})
        return rows

    def test_control_strata_and_frozen_model_messages(self):
        rows = self.rows()
        unchanged = copy.deepcopy(rows)
        selected = controls(rows)
        self.assertEqual(Counter(row['metadata']['countdown_task']['band'] for row in selected),
                         {'b0_easy': 3, 'b1_4-7': 3, 'b2_2-3': 3, 'b3_1': 3, 'impossible': 4})
        original = {row['metadata']['source_row']: row for row in rows}
        for row in requests(rows, selected, 0):
            source = original[row['metadata']['evaluation_question_id']]
            self.assertEqual(row['messages'], source['messages'])
            self.assertEqual(row['tools'], source['tools'])
        self.assertEqual(rows, unchanged)

    def test_primary_seeds_are_independent_and_replay_seeds_match_across_starts(self):
        rows = self.rows()
        primary, replay = [], []
        for restart in range(3):
            values = requests(rows, controls(rows), restart)
            self.assertEqual(len({r['metadata']['source_row'] for r in values}), len(values))
            primary.extend(r['metadata']['evaluation_sampling_seed'] for r in values
                           if r['metadata']['evaluation_component'] == 'primary')
            replay.append({(r['metadata']['evaluation_question_id'], r['metadata']['stochastic_replica']):
                           r['metadata']['evaluation_sampling_seed'] for r in values
                           if r['metadata']['evaluation_component'] == 'replay_control'})
        self.assertEqual(len(primary), len(set(primary)))
        self.assertEqual(replay[0], replay[1])
        self.assertEqual(replay[1], replay[2])
        self.assertFalse(set(primary) & set(replay[0].values()))
        self.assertTrue(all(0 <= seed < 2**31-40 for seed in primary))
        with self.assertRaises(ValueError):
            requests(rows, controls(rows), 3)

    def test_protected_primary_draws_are_disjoint_while_replay_controls_stay_fixed(self):
        from experiments.tcs_async_rl.countdown_sampled_protocol import PRIMARY_SEED, PROTECTED_PRIMARY_SEED

        rows = self.rows()
        primary, protected = set(), set()
        for restart in range(3):
            old = requests(rows, controls(rows), restart)
            new = requests(rows, controls(rows), restart, primary_seed_base=PROTECTED_PRIMARY_SEED)
            by_id = lambda items: {r['metadata']['source_row']: r for r in items}
            before, after = by_id(old), by_id(new)
            self.assertEqual(before.keys(), after.keys())
            for identity, a in before.items():
                b = after[identity]
                self.assertEqual(a['messages'], b['messages'])
                self.assertEqual(a['tools'], b['tools'])
                if a['metadata']['evaluation_component'] == 'replay_control':
                    self.assertEqual(a, b)
                else:
                    primary.add(a['metadata']['evaluation_sampling_seed'])
                    protected.add(b['metadata']['evaluation_sampling_seed'])
        self.assertFalse(primary & protected)
        self.assertEqual(len(primary), len(protected))
        self.assertTrue(all(0 <= seed < 2**31-40 for seed in protected))
        config = self.config()
        config['stochastic_validation'].update(evaluation_set='protected', primary_sampling_seed_base=PRIMARY_SEED)
        with self.assertRaises(ValueError):
            verify_stochastic_ready(config, Path('/unused'))
        config['stochastic_validation']['primary_sampling_seed_base'] = PROTECTED_PRIMARY_SEED
        verify_stochastic_ready(config, Path('/unused'))

    def config(self):
        path = Path(__file__).parents[2]/'experiments/tcs_async_rl/toy-cd-4b-solvable-grpo-s1701-v3.json'
        config = json.loads(path.read_text())
        config.update(status=STATUS, authorization_file=AUTHORIZATION, evaluation_only=True)
        config['shared'].update(eval_temperature=1., eval_top_p=1., eval_top_k=-1,
                                n_samples_per_eval_prompt=1, eval_max_response_len=16384)
        apply_profile(config, COUNTDOWN_COMMON_PROFILE)
        config['stochastic_validation'] = {'profile': PROFILE, 'restart': 0, 'restarts': 3,
                                           'replicas': 2, 'exact_text_agreement_required': False,
                                           'source_policy': 'initial_hf'}
        return config

    def test_new_protocol_accepts_variation_without_any_greedy_proof(self):
        from experiments.tcs_async_rl.toy_authorization import COUNTDOWN_SAMPLED_AUTHORIZATIONS

        for authorization in COUNTDOWN_SAMPLED_AUTHORIZATIONS:
            config = self.config()
            config['authorization_file'] = authorization
            verify_stochastic_ready(config, Path('/no-greedy-proof-needed'))
            config['shared']['sglang_disable_radix_cache'] = False
            with self.assertRaises(ValueError):
                verify_stochastic_ready(config, Path('/no-greedy-proof-needed'))

    def test_changed_weights_model_or_sampler_do_not_pass(self):
        for section, key, value in [('model', 'revision', 'other'), ('shared', 'eval_top_k', 1)]:
            config = self.config()
            config[section][key] = value
            with self.assertRaises(ValueError):
                verify_stochastic_ready(config, Path('/unused'))
        config = self.config()
        config['stochastic_validation']['source_policy'] = 'trained'
        config['evaluation_source'] = {'run': 'wrong', 'comparison': 'weights_only'}
        with self.assertRaises(ValueError):
            verify_stochastic_ready(config, Path('/unused'))

    def test_native_wrapper_accepts_new_authorization_without_changing_sampling(self):
        args = resolved_args(self.config(), arm='reference', work_dir=Path('/work'),
                             run_dir=Path('/run'), run_id='sampled')
        self.assertEqual(args['eval_top_k'], -1)
        self.assertEqual(args['eval_max_response_len'], 16384)
        self.assertTrue(args['no_load_optim'])
        self.assertFalse(args['use_wandb'])

    def test_worst_case_budget_counts_only_this_authorization_and_submitted_jobs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, auth, submitted in [('one', AUTHORIZATION, True), ('old', 'old.json', True),
                                          ('prepared', AUTHORIZATION, False)]:
                d = root/f'toy-{name}'
                d.mkdir()
                (d/'submission.json').write_text(json.dumps({'job_id': '1' if submitted else None,
                                                            'walltime_seconds': 3600}))
                (d/'approved-config.json').write_text(json.dumps({'authorization_file': auth,
                                                                  'allocation': {'physical_gpus': 1}}))
            with patch('experiments.tcs_async_rl.toy_submit.RUNS', root), \
                    patch('experiments.tcs_async_rl.toy_submit.remote', return_value='1|PENDING|0\n') as remote:
                self.assertEqual(reserved_budget_seconds(AUTHORIZATION), 3600)
                remote.return_value = '1|CANCELLED by 3414|0\n'
                self.assertEqual(reserved_budget_seconds(AUTHORIZATION), 0)
                remote.return_value = '1|COMPLETED|123\n'
                self.assertEqual(reserved_budget_seconds(AUTHORIZATION), 123)
                remote.return_value = ''
                self.assertEqual(reserved_budget_seconds(AUTHORIZATION), 3600)

    def test_calendar_extension_charges_original_and_replacement_reservations_together(self):
        from experiments.tcs_async_rl.toy_authorization import COUNTDOWN_SAMPLED_AUTHORIZATIONS

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for job, auth in zip(('1', '2'), COUNTDOWN_SAMPLED_AUTHORIZATIONS, strict=True):
                d = root/f'toy-{job}'
                d.mkdir()
                (d/'submission.json').write_text(json.dumps({'job_id': job, 'walltime_seconds': 3600}))
                (d/'approved-config.json').write_text(json.dumps({'authorization_file': auth,
                                                                  'allocation': {'physical_gpus': 1}}))
            with patch('experiments.tcs_async_rl.toy_submit.RUNS', root), \
                    patch('experiments.tcs_async_rl.toy_submit.remote',
                          return_value='1|COMPLETED|1200\n2|PENDING|0\n'):
                for auth in COUNTDOWN_SAMPLED_AUTHORIZATIONS:
                    self.assertEqual(reserved_budget_seconds(auth), 4800)

    def test_calendar_extension_cannot_raise_compute_caps_or_open_an_unbounded_window(self):
        from experiments.tcs_async_rl.toy_authorization import COUNTDOWN_SAMPLED_AUTHORIZATIONS, load_authorization

        original = {'agent_session_uuid': 'same', 'started_at_utc': '2026-11-30T06:00:00+00:00',
                    'deadline_utc': '2026-11-30T18:00:00+00:00', 'maximum_simultaneous_gpus': 8,
                    'maximum_allocated_gpu_seconds': 144000, 'maximum_reserved_gpu_seconds': 144000,
                    'prior_exploration_gpu_hours': 45., 'combined_gpu_hour_ceiling': 85.}
        extension = {**original, 'deadline_utc': '2026-12-01T06:00:00+00:00',
                     'shared_gpu_budget_authorization': COUNTDOWN_SAMPLED_AUTHORIZATIONS[0]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/COUNTDOWN_SAMPLED_AUTHORIZATIONS[0]).write_text(json.dumps(original))
            path = root/COUNTDOWN_SAMPLED_AUTHORIZATIONS[1]
            path.write_text(json.dumps(extension))
            self.assertEqual(load_authorization(root, path.name), extension)
            for key, value in [('maximum_reserved_gpu_seconds', 144001),
                               ('maximum_allocated_gpu_seconds', 144001),
                               ('maximum_simultaneous_gpus', 9), ('agent_session_uuid', 'other'),
                               ('deadline_utc', '2026-12-01T06:00:01+00:00'),
                               ('shared_gpu_budget_authorization', 'other.json')]:
                path.write_text(json.dumps({**extension, key: value}))
                with self.assertRaises(ValueError):
                    load_authorization(root, path.name)

    def test_cleanup_refuses_active_allocations_and_shared_caches(self):
        from experiments.tcs_async_rl.countdown_sampled_supervise import cleanup_terminal_transients

        with tempfile.TemporaryDirectory() as temporary:
            d = Path(temporary)/'toy-private'
            d.mkdir()
            (d/'submission.json').write_text(json.dumps({
                'session_uuid': '01a1ed24-1032-7731-910b-824f484f5f71', 'job_id': '123',
                'work_dir': '/work', 'remote_run': '/work/runs/toy-private'}))
            config = {'allocation': {'jit_cache_namespace': 'mi3501x'}}
            (d/'approved-config.json').write_text(json.dumps(config))
            (d/'manifest.json').write_text(json.dumps({'qualification': {'container': {'uri': 'docker://image@sha256:abc'}}}))
            with patch('experiments.tcs_async_rl.countdown_sampled_supervise.remote_state',
                       return_value={'state': 'RUNNING'}) as state, \
                    patch('experiments.tcs_async_rl.countdown_sampled_supervise.remote',
                          return_value='{"removed":[],"free_bytes":123}') as command:
                with self.assertRaises(ValueError):
                    cleanup_terminal_transients(d)
                command.assert_not_called()
                state.return_value = {'state': 'COMPLETED'}
                with self.assertRaises(ValueError):
                    cleanup_terminal_transients(d)
                command.assert_not_called()
                config['allocation']['jit_cache_namespace'] = 'mi3501x-toy-private'
                (d/'approved-config.json').write_text(json.dumps(config))
                cleanup_terminal_transients(d)
                code = command.call_args.args[0][-1]
                self.assertIn('/work/runs/toy-private/ray', code)
                self.assertIn('/work/cache/triton/abc.sandbox/mi3501x-toy-private', code)
                self.assertNotIn('/checkpoints', code)
                self.assertNotIn('/cache/aiter', code)

    def test_serial_dependencies_bound_peak_gpus_without_limiting_queue_depth(self):
        jobs = {str(i): {'gpus': 1, 'parent': None, 'dependency': '', 'authorization': AUTHORIZATION}
                for i in range(8)}
        live = set(jobs)
        self.assertEqual(count_reservations(jobs, live), 8)
        self.assertEqual(reservation_after_add(jobs, live, gpus=1, parent='0',
                         dependency='afterok:999:0', authorization=AUTHORIZATION), 8)
        self.assertEqual(reservation_after_add(jobs, live, gpus=1, parent=None,
                         dependency='afterok:999', authorization=AUTHORIZATION), 9)
        jobs['8'] = {'gpus': 1, 'parent': '0', 'dependency': 'afterok:999:0', 'authorization': AUTHORIZATION}
        jobs['9'] = {'gpus': 1, 'parent': '8', 'dependency': 'afterok:999:8', 'authorization': AUTHORIZATION}
        live.update(('8', '9'))
        self.assertEqual(count_reservations(jobs, live), 8)
        self.assertEqual(count_reservations(jobs, live-{'0', '8'}), 8)
        for parent, gpus, dependency, authorization in [
                ('0', 1, 'afterok:0', AUTHORIZATION),  # Forking an existing lane.
                ('missing', 1, 'afterok:999', AUTHORIZATION),
                ('1', 2, 'afterok:1', AUTHORIZATION),
                ('1', 1, 'afterok:999', AUTHORIZATION),
                ('1', 1, 'afterok:1', 'other.json')]:
            with self.assertRaises(ValueError):
                reservation_after_add(jobs, live, gpus=gpus, parent=parent,
                                      dependency=dependency, authorization=authorization)

    def test_publication_recovery_checks_existing_points_before_skipping_them(self):
        from experiments.tcs_async_rl.countdown_sampled_wandb import checked_history

        expected = [{'evaluation/block': 0, 'Success/solve_rate': .5},
                    {'evaluation/block': 1, 'Success/solve_rate': .75}]
        self.assertEqual(checked_history(expected[:1], expected), [0])
        self.assertEqual(checked_history(expected, expected), [0, 1])
        with self.assertRaises(ValueError):
            checked_history([expected[0], expected[0]], expected)
        with self.assertRaises(ValueError):
            checked_history([{'evaluation/block': 0, 'Success/solve_rate': 1.}], expected)

    def test_reference_loading_metadata_keeps_sets_and_rejects_unknown_objects(self):
        from experiments.tcs_async_rl.countdown_reference_probe import loading_metadata_default
        from experiments.tcs_async_rl.gsm8k_artifacts import write_json

        loading = {'missing_keys': set(), 'unexpected_keys': {'vision.z', 'vision.a'},
                   'nested': {'keys': frozenset({'second', 'first'})}, 'error_msgs': []}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'reference-forward.json'
            write_json(path, {'loading': loading}, default=loading_metadata_default)
            actual = json.loads(path.read_text())['loading']
            self.assertEqual(actual['unexpected_keys'], ['vision.a', 'vision.z'])
            self.assertEqual(actual['nested']['keys'], ['first', 'second'])
            self.assertEqual(actual['missing_keys'], [])
            self.assertIsInstance(loading['unexpected_keys'], set)
            with self.assertRaises(TypeError):
                write_json(path, {'unexpected': object()}, default=loading_metadata_default)

    def test_publication_waits_for_eventually_visible_config_without_accepting_wrong_hash(self):
        from experiments.tcs_async_rl.countdown_sampled_wandb import verify

        pending = {'run_path': 'entity/project/run', 'metrics': {'gain': .25},
                   'expected_blocks': [0], 'expected_history': [{'evaluation/block': 0}],
                   'expected_file_sizes': {}, 'analysis_sha256': 'frozen-sha'}
        remote = Mock(state='finished', summary={'gain': .25}, config={}, url='https://example.com/run')
        remote.scan_history.return_value = [{'evaluation/block': 0}]
        remote.files.return_value = []
        api = Mock()
        api.run.return_value = remote
        with tempfile.TemporaryDirectory() as temporary, \
                patch.dict('sys.modules', {'wandb': Mock(Api=Mock(return_value=api))}), \
                patch('experiments.tcs_async_rl.countdown_sampled_wandb.time.sleep') as sleep:
            directory = Path(temporary)
            sleep.side_effect = lambda _: remote.config.update(analysis_sha256='frozen-sha')
            self.assertTrue(verify(directory, pending)['verified'])
            self.assertEqual(api.run.call_count, 2)
            sleep.assert_called_once()
            remote.config = {'analysis_sha256': 'different-analysis'}
            sleep.side_effect = None
            with self.assertRaises(RuntimeError):
                verify(directory, pending)


if __name__ == '__main__':
    unittest.main()
