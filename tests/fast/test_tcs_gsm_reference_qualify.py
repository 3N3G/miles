import copy
import unittest

from experiments.tcs_async_rl.toy_gsm_reference_qualify import compare


class GSMReferenceQualificationTests(unittest.TestCase):
    def setUp(self):
        self.reference = {'source_policy': 'initial_hf', 'model': {'id': 'pinned'},
                          'profile': {'backend': 'torch'}, 'runtime': {}, 'validation_sha256': 'same',
                          'run': 'first', 'hf': {'verified': True},
                          'rows': {str(i): {'tokens': [1, 2, 3], 'response_length': 1, 'reward': i % 2}
                                   for i in range(256)}}

    def test_token_threshold_never_overrides_changed_correctness_or_weights(self):
        other = copy.deepcopy(self.reference)
        self.assertTrue(compare(self.reference, other, equal_weights=True)['passed'])
        for i in range(12):
            other['rows'][str(i)]['tokens'][-1] = 4
        self.assertTrue(compare(self.reference, other, equal_weights=True)['passed'])
        other['rows']['12']['tokens'][-1] = 4
        self.assertFalse(compare(self.reference, other, equal_weights=True)['passed'])
        self.assertFalse(compare(self.reference, self.reference, equal_weights=False)['passed'])
        other = copy.deepcopy(self.reference)
        other['rows']['0']['reward'] = 1
        self.assertFalse(compare(self.reference, other, equal_weights=True)['passed'])

    def test_prompt_and_profile_mismatch_are_errors(self):
        other = copy.deepcopy(self.reference)
        other['rows']['0']['tokens'][0] = 99
        with self.assertRaises(ValueError):
            compare(self.reference, other, equal_weights=True)
        other = copy.deepcopy(self.reference)
        other['profile'] = {'backend': 'aiter'}
        with self.assertRaises(ValueError):
            compare(self.reference, other, equal_weights=True)
