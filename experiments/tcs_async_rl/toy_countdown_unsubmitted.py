"""Find exact arithmetic candidates inside capped answers without changing rewards."""

import argparse
import json
import re
from pathlib import Path

from experiments.tcs_async_rl.countdown_independent_audit import exact_value
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.toy_finalize_inference import read_trace

EXPRESSION_RUN = re.compile(r'[0-9()+*/×÷−\- \t]{7,}')


def candidates(text, numbers, target):
    found = set()
    for line in text.splitlines():
        for match in EXPRESSION_RUN.finditer(line):
            if ((match.start() and (line[match.start()-1].isalnum() or line[match.start()-1] in '._'))
                    or (match.end() < len(line) and (line[match.end()].isalnum() or line[match.end()] in '._'))):
                continue
            expression = match[0].strip()
            if not expression or len(expression) > 512:
                continue
            try:
                value = exact_value(expression, numbers)
            except (SyntaxError, ValueError, ZeroDivisionError):
                continue
            if value == int(target):
                found.add(expression)
    return sorted(found)


def audit(source_audit, runs):
    source = json.loads(source_audit.read_text())
    results = []
    for run in source['runs']:
        scanned, capped, solvable_capped, hits = 0, 0, 0, []
        for batch in run['batches']:
            rows = read_trace(runs/run['run'], batch['trace'])
            scanned += len(rows)
            for index, row in enumerate(rows):
                if row['status'] != 'truncated' or row['reward']['solved']:
                    continue
                capped += 1
                solvable_capped += row['reward']['solvable']
                task = row['metadata']['countdown_task']
                expressions = set()
                for message in row['metadata']['messages']:
                    if message['role'] == 'assistant':
                        expressions.update(candidates(message['content'], task['numbers'], task['target']))
                if expressions:
                    if not row['reward']['solvable']:
                        raise ValueError('An impossible certificate conflicts with a valid model expression')
                    hits.append({'trace': batch['trace'], 'sample_index': index,
                                 'expressions': sorted(expressions), 'sample': row})
        results.append({'run': run['run'], 'scanned_answers': scanned, 'capped_failures': capped,
                        'solvable_capped_failures': solvable_capped,
                        'capped_answers_with_valid_generated_expression': len(hits), 'hits': hits})
    return {'runs': results, 'new_inference': False, 'reward_unchanged': True,
            'method': 'Scan arithmetic character runs within assistant lines, then exact independent AST verification.',
            'limit': 'Incomplete candidate extraction. A miss does not prove no valid expression exists in the prose.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-audit', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = audit(args.source_audit, args.runs)
    write_json(args.output, result)
    print(json.dumps([{key: value for key, value in row.items() if key != 'hits'} for row in result['runs']]))
