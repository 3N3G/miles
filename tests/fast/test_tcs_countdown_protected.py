import json
import tempfile
import unittest
from pathlib import Path

from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_countdown_protected import protected_validation


class ProtectedCountdownTest(unittest.TestCase):
    def test_selection_hash_data_integrity_and_no_witness_in_model_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root/'toy-countdown-data-v2'
            protected = data/'protected-eval'
            protected.mkdir(parents=True)
            tasks = [{'id': str(i), 'kind': 'countdown', 'target': str(1000+i), 'n': 4,
                      'numbers': list(range(2, 12)), 'band': 'b3_1', 'subsets': 1,
                      'example': 'protected witness'} for i in range(146)]
            path = protected/'eval.jsonl'
            path.write_text(''.join(json.dumps(row)+'\n' for row in tasks))
            (data/'preparation.json').write_text(json.dumps({'protected_unique_pairs': 146,
                'protected_eval': {'eval.jsonl': {'sha256': file_sha256(path), 'rows': 146}}}))
            source = root/'policy'
            source.mkdir()
            (source/'approved-config.json').write_text(json.dumps({'condition': 'solvable'}))
            (source/'train.jsonl').write_text(json.dumps({'metadata': {'countdown_task': {
                'numbers': list(range(2, 12)), 'target': '99999'}}})+'\n')
            analysis = root/'analysis'
            analysis.mkdir()
            (analysis/'analysis.json').write_text(json.dumps({'comparisons': [{'source_policy': 'policy',
                'comparisons': {'solvable_success': {'after_mean': .5}}}]}))
            selection = root/'selection.json'
            choice = {'source_policy': 'policy', 'criterion': 'highest_mean_solvable_development_success',
                      'new_training_after_selection': False, 'analysis_run': 'analysis',
                      'analysis_sha256': file_sha256(analysis/'analysis.json')}
            selection.write_text(json.dumps(choice))
            rows, proof = protected_validation(root, 'policy', selection=selection)
            self.assertEqual(len(rows), 146)
            self.assertEqual(proof['train_overlap'], 0)
            self.assertEqual(len({row['metadata']['source_row'] for row in rows}), 146)
            self.assertTrue(all('example' not in row['metadata']['countdown_task'] for row in rows))
            self.assertTrue(all('protected witness' not in json.dumps(row) for row in rows))
            path.write_text(path.read_text()+'\n')
            with self.assertRaises(ValueError):
                protected_validation(root, 'policy', selection=selection)
            choice['analysis_sha256'] = 'changed'
            selection.write_text(json.dumps(choice))
            with self.assertRaises(ValueError):
                protected_validation(root, 'policy', selection=selection)

    def test_rejects_cherry_picked_development_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            analysis = root/'analysis'
            analysis.mkdir()
            (analysis/'analysis.json').write_text(json.dumps({'comparisons': [
                {'source_policy': 'a', 'comparisons': {'solvable_success': {'after_mean': .4}}},
                {'source_policy': 'b', 'comparisons': {'solvable_success': {'after_mean': .5}}}]}))
            selection = root/'selection.json'
            selection.write_text(json.dumps({'source_policy': 'a', 'criterion': 'highest_mean_solvable_development_success',
                'new_training_after_selection': False, 'analysis_run': 'analysis',
                'analysis_sha256': file_sha256(analysis/'analysis.json')}))
            with self.assertRaises(ValueError):
                protected_validation(root, 'a', selection=selection)


if __name__ == '__main__':
    unittest.main()
