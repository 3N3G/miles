"""Stage the original protected Countdown union only after frozen development selection."""

import hashlib
import json
from pathlib import Path

from experiments.tcs_async_rl.countdown_env import format_input
from experiments.tcs_async_rl.countdown_prepare import task_key
from experiments.tcs_async_rl.rl_artifacts import file_sha256


def protected_validation(runs, source_run, *, selection):
    choice = json.loads(selection.read_text())
    if (choice['source_policy'] != source_run or choice['criterion'] != 'highest_mean_solvable_development_success'
            or choice['new_training_after_selection'] is not False):
        raise ValueError('Require a frozen development-only policy selection')
    analysis = runs/choice['analysis_run']/'analysis.json'
    if file_sha256(analysis) != choice['analysis_sha256']:
        raise ValueError('Selection analysis changed')
    report = json.loads(analysis.read_text())
    candidates = report['comparisons']
    selected = min(candidates, key=lambda row: (-row['comparisons']['solvable_success']['after_mean'], row['source_policy']))
    if selected['source_policy'] != source_run:
        raise ValueError('Selection does not follow its declared development criterion')
    source = runs/source_run
    config = json.loads((source/'approved-config.json').read_text())
    allow = config['condition'] == 'mixed-giveup'
    original = runs/'toy-countdown-data-v2'
    preparation = json.loads((original/'preparation.json').read_text())
    tasks = {}
    provenance = {}
    for name, expected in preparation['protected_eval'].items():
        path = original/'protected-eval'/name
        if file_sha256(path) != expected['sha256']:
            raise ValueError('Protected data bytes changed')
        provenance[name] = expected
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = task_key(row)
            if key in tasks:
                if tasks[key]['subsets'] != row['subsets']:
                    raise ValueError('Conflicting protected solvability certificates')
                continue
            identity = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
            tasks[key] = {field: row[field] for field in ('kind', 'target', 'n', 'numbers', 'band', 'subsets')}
            tasks[key]['id'] = 'cd_protected_'+identity
    if len(tasks) != preparation['protected_unique_pairs'] or len(tasks) != 146:
        raise ValueError('Protected union changed')
    with (source/'train.jsonl').open() as stream:
        train_keys = {task_key(json.loads(line)['metadata']['countdown_task']) for line in stream}
    if tasks.keys() & train_keys:
        raise ValueError('Protected questions occur in training')
    rows = []
    for key in sorted(tasks):
        row = format_input(tasks[key], allow_give_up=allow, split='protected-evaluation', plan_before_call=False)
        row['metadata'].update(thinking_enabled=True, max_output_tokens_per_turn=16384)
        rows.append(row)
    return rows, {'role': 'protected_evaluation', 'source_files': provenance,
                  'selection_path': str(selection), 'selection_sha256': file_sha256(selection),
                  'unique_pairs': len(rows), 'train_overlap': 0, 'witnesses_removed_from_metadata': True}
