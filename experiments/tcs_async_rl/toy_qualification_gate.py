"""Reject dependent training before the declared native software check passes."""

import json
import math
import re

from experiments.tcs_async_rl.native_metrics import read_native_metrics


def verify(prerequisite, *, work_dir, model, reward):
    name = prerequisite['run']
    if re.fullmatch(r'toy-[a-z0-9-]+', name) is None:
        raise ValueError('Invalid prerequisite run name')
    source = work_dir / 'runs' / name
    submission = json.loads((source / 'submission.json').read_text())
    config = json.loads((source / 'approved-config.json').read_text())
    complete = json.loads((source / 'control-complete.json').read_text())
    updates = prerequisite['optimizer_updates']
    # Initialization provenance differs for a restored policy, not its model identity.
    source_model = {key: value for key, value in config['model'].items() if key != 'fresh_initialization_per_arm'}
    target_model = {key: value for key, value in model.items() if key != 'fresh_initialization_per_arm'}
    if (submission['source_commit'] != prerequisite['source_commit'] or source_model != target_model
            or config['reward'] != reward):
        raise ValueError('Prerequisite source, model or reward differs')
    if (not complete['completed'] or complete['uninformative'] or complete.get('evaluation_only')
            or complete['optimizer_updates'] != updates):
        raise ValueError('Prerequisite did not complete the required optimizer updates')
    native = read_native_metrics(source, allow_pending=True, require_publication=True)
    if len(native) != updates or any(not math.isfinite(value) for row in native for value in row.values()
                                     if isinstance(value, (int, float))):
        raise ValueError('Prerequisite native metrics are incomplete or nonfinite')
    if not any(row.get('train/grad_norm', 0) > 0 for row in native):
        raise ValueError('Prerequisite has no nonzero gradient')
    iteration = int((source / 'checkpoints/latest_checkpointed_iteration.txt').read_text())
    files = [p for p in (source / 'checkpoints' / f'iter_{iteration:07d}').rglob('*.distcp') if p.is_file()]
    if iteration != updates - 1 or not files or not all(p.stat().st_size for p in files):
        raise ValueError('Prerequisite checkpoint is missing or at the wrong optimizer boundary')
    with (source / 'events/main.jsonl').open() as stream:
        events = [json.loads(line) for line in stream]
    checksums = {row['rollout_id']: row['engine_checksums'] for row in events
                 if row.get('type') == 'inference_engine_weight_checksum'}
    if -1 not in checksums or iteration not in checksums or checksums[-1] == checksums[iteration]:
        raise ValueError('Prerequisite lacks changed published policy checksums')
    return {'passed': True, 'run': name, 'source_commit': submission['source_commit'],
            'optimizer_updates': updates, 'finite_published_metrics': len(native),
            'checkpoint_iteration': iteration, 'checkpoint_distcp_bytes': sum(p.stat().st_size for p in files),
            'published_policy_checksums_changed': True}
