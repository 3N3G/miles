import datetime
import unittest

from experiments.tcs_async_rl.toy_compute_ledger import summarize


class ComputeLedgerTests(unittest.TestCase):
    def test_counts_physical_gpu_time_and_end_before_start_at_same_time(self):
        def row(start, end, seconds, gpus, state='COMPLETED'):
            return {'start_utc': start, 'end_utc': end, 'elapsed_seconds': seconds,
                    'physical_gpus': gpus, 'state': state}
        rows = [row('2026-11-29T10:00:00', '2026-11-29T11:00:00', 3600, 2),
                row('2026-11-29T10:30:00', '2026-11-29T11:00:00', 1800, 1),
                row('2026-11-29T11:00:00', 'Unknown', 1800, 1, 'RUNNING'),
                row('Unknown', 'Unknown', 0, 8, 'CANCELLED')]
        result = summarize(rows, datetime.datetime(2026, 11, 29, 11, 30, tzinfo=datetime.UTC))
        self.assertEqual(result['physical_gpu_hours'], 3)
        self.assertEqual(result['maximum_simultaneous_physical_gpus_observed'], 3)
        self.assertFalse(result['all_terminal'])
