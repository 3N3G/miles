import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.tcs_async_rl.toy_qualification_gate import verify


class QualificationGateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)
        self.source = self.work / 'runs/toy-qualifier'
        self.source.mkdir(parents=True)
        self.model, self.reward = {'repo_id': 'pinned-model'}, {'protocol': 'exact'}
        self.prerequisite = {'run': 'toy-qualifier', 'source_commit': 'frozen', 'optimizer_updates': 4}
        self.write('submission.json', {'source_commit': 'frozen'})
        self.write('approved-config.json', {'model': self.model, 'reward': self.reward})
        self.write('control-complete.json', {'completed': True, 'uninformative': False, 'optimizer_updates': 4})
        checkpoint = self.source / 'checkpoints/iter_0000003'
        checkpoint.mkdir(parents=True)
        (checkpoint / 'model.distcp').write_bytes(b'nonempty')
        (self.source / 'checkpoints/latest_checkpointed_iteration.txt').write_text('3')
        (self.source / 'events').mkdir()
        (self.source / 'events/main.jsonl').write_text(''.join(json.dumps({
            'type': 'inference_engine_weight_checksum', 'rollout_id': step,
            'engine_checksums': [{'weight': value}]}) + '\n' for step, value in [(-1, 1), (3, 2)]))
        self.native = [{'optimizer_step': i, 'train/grad_norm': .5} for i in range(4)]

    def write(self, name, value):
        (self.source / name).write_text(json.dumps(value))

    def check_gate(self):
        with patch('experiments.tcs_async_rl.toy_qualification_gate.read_native_metrics', return_value=self.native):
            return verify(self.prerequisite, work_dir=self.work, model=self.model, reward=self.reward)

    def test_complete_published_check_passes(self):
        self.assertTrue(self.check_gate()['passed'])

    def test_restoration_provenance_does_not_change_pinned_model_identity(self):
        self.write('approved-config.json', {'model': {**self.model, 'fresh_initialization_per_arm': True},
                                           'reward': self.reward})
        self.model = {**self.model, 'fresh_initialization_per_arm': False}
        self.assertTrue(self.check_gate()['passed'])
        self.model['revision'] = 'different-weights'
        with self.assertRaisesRegex(ValueError, 'source, model or reward'): self.check_gate()

    def test_early_timer_stop_does_not_qualify_four_updates(self):
        self.write('control-complete.json', {'completed': True, 'uninformative': False, 'optimizer_updates': 2})
        with self.assertRaisesRegex(ValueError, 'required optimizer'): self.check_gate()

    def test_nonfinite_or_unpublished_updates_are_rejected(self):
        self.native.pop()
        with self.assertRaisesRegex(ValueError, 'incomplete or nonfinite'): self.check_gate()
        self.native.append({'optimizer_step': 3, 'train/grad_norm': float('nan')})
        with self.assertRaisesRegex(ValueError, 'incomplete or nonfinite'): self.check_gate()

    def test_wrong_source_or_empty_checkpoint_is_rejected(self):
        self.write('submission.json', {'source_commit': 'other'})
        with self.assertRaisesRegex(ValueError, 'source, model or reward'): self.check_gate()
        self.write('submission.json', {'source_commit': 'frozen'})
        (self.source / 'checkpoints/iter_0000003/model.distcp').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'checkpoint'): self.check_gate()

    def test_unchanged_policy_is_rejected(self):
        path = self.source / 'events/main.jsonl'
        path.write_text(path.read_text().replace('"weight": 2', '"weight": 1'))
        with self.assertRaisesRegex(ValueError, 'changed published'): self.check_gate()
