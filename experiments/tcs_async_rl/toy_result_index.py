"""Index this session's terminal jobs and their verified immutable result receipts."""

import argparse
import datetime
import json
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256

PUBLICATIONS = ('final-publication.json', 'failure-publication.json', 'archive-publication.json',
                'final-archive.json', 'failure-archive.json', 'archive.json')


def publication(directory):
    for name in PUBLICATIONS:
        path = directory/name
        if not path.is_file():
            continue
        receipt = json.loads(path.read_text())
        if not receipt.get('verified'):
            continue
        revision = receipt['commit_url'].rsplit('/', 1)[1]
        readback = directory/'archive-readbacks'/f'{revision}.json'
        proof = json.loads(readback.read_text())
        if proof['revision'] != revision or not proof['verified']:
            raise ValueError('Publication has no matching immutable file readback')
        return {'receipt_file': name, 'receipt': receipt, 'readback_sha256': file_sha256(readback),
                'readback_files': len(proof['verified'])}
    raise ValueError(f'No verified result publication for {directory.name}')


def collect(ledger_path, output):
    ledger = json.loads(ledger_path.read_text())
    if not ledger['summary']['all_terminal']:
        raise ValueError('The result index requires all scheduler jobs to be terminal')
    runs = ledger_path.parent.parent
    jobs = []
    for item in ledger['jobs']:
        directory = runs/item['run']
        submission = json.loads((directory/'submission.json').read_text())
        if submission['session_uuid'] != ledger['session_uuid'] or str(submission['job_id']) != item['job_id']:
            raise ValueError('Accounting and frozen session identity differ')
        finalizations = [name for name in ('toy-finalization.json', 'toy-inference-finalization.json',
                                          'reference-finalization.json',
                                          'qualification-results.json', 'terminal-inspection.json',
                                          'probe-complete.json', 'canceled-before-start-verification.json')
                         if (directory/name).is_file()]
        jobs.append({**item, 'publication': publication(directory),
                     'outcome_documents': {name: file_sha256(directory/name) for name in finalizations}})
    repo = Path(__file__).resolve().parents[2]
    authorization = json.loads((repo/'experiments/tcs_async_rl/toy_exploration_20261129.authorization.json').read_text())
    started = datetime.datetime.fromisoformat(authorization['started_at_utc']).timestamp()
    auxiliary = []
    for directory in sorted(runs.glob('toy-*')):
        if not directory.is_dir() or directory == output or (directory/'submission.json').exists():
            continue
        candidates = [directory/name for name in PUBLICATIONS if (directory/name).is_file()]
        if candidates and any(path.stat().st_mtime >= started for path in candidates):
            auxiliary.append({'run': directory.name, 'publication': publication(directory)})
    result = {'session_uuid': ledger['session_uuid'], 'code_commit': subprocess.check_output(
                  ['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
              'captured_at_utc': datetime.datetime.now(datetime.UTC).isoformat(),
              'compute': ledger['summary'], 'jobs': jobs, 'auxiliary_archives': auxiliary,
              'publication_coverage': {'submitted_jobs': len(jobs), 'verified_job_archives': len(jobs),
                                       'all_have_matching_immutable_readbacks': True},
              'limits': ['Scheduler COMPLETED means the script ended, not that its scientific qualification passed.',
                         'Failed qualifications and canceled-before-start reservations remain in the index.',
                         'Some early receipts use the preserved legacy schema.',
                         'Checkpoints remain on AMD and are excluded from result uploads.']}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'result-index.json', result)
    print(json.dumps({'jobs': len(jobs), 'verified_job_archives': len(jobs),
                      'auxiliary_archives': len(auxiliary), 'compute': ledger['summary']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    collect(args.ledger, args.output)
