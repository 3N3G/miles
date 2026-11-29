"""Independently verify arithmetic and model provenance for saved Countdown solves."""

import argparse
import ast
import collections
import html
import json
import re
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.toy_finalize_inference import read_trace


def exact_value(expression, numbers):
    leaves = []

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            leaves.append(node.value)
            value = node.value
        elif isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div) and left % right == 0:
                value = left // right
            else:
                raise ValueError('Forbidden operator or noninteger division')
        else:
            raise ValueError('Expression contains a forbidden node')
        if value <= 0:
            raise ValueError('Nonpositive intermediate value')
        return value

    # Accept the environment's spelling variants without using its evaluator or substitution table.
    spelling = expression.translate(str.maketrans({'×': '*', '·': '*', '⋅': '*', '÷': '/',
                                                  '−': '-', '–': '-', '—': '-'}))
    value = visit(ast.parse(spelling.partition('=')[0].strip(), mode='eval').body)
    if len(leaves) != 4 or collections.Counter(leaves) - collections.Counter(numbers):
        raise ValueError('Expression does not select four available cards')
    return value


def verify_rows(rows, *, trace):
    verified = []
    for row in rows:
        if not row['reward']['solved']:
            continue
        meta = row['metadata']
        last = meta['countdown_transcript'][-1]
        if last['name'] != 'check':
            raise ValueError('Solve has no final check')
        expression = last['arguments']['expression']
        if exact_value(expression, meta['countdown_task']['numbers']) != int(meta['countdown_task']['target']):
            raise ValueError('Independent arithmetic disagrees with recorded success')
        assistant = next(message['content'] for message in reversed(meta['messages']) if message['role'] == 'assistant')
        if meta.get('thinking_enabled'):
            assistant = assistant.rsplit('</think>', 1)[1]
        xml = re.search(r'<parameter=expression>\s*(.*?)\s*</parameter>', assistant, re.DOTALL)
        if xml:
            actual = html.unescape(xml[1].strip())
        else:
            call = re.search(r'<tool_call>\s*(.*?)\s*</tool_call>', assistant, re.DOTALL)
            actual = json.loads(call[1])['arguments']['expression']
        if actual != expression:
            raise ValueError('Executed expression differs from the model action')
        verified.append({'id': meta['source_row'], 'expression': expression, 'value': int(meta['countdown_task']['target'])})
    result = {'trace': trace, 'answers': len(rows), 'solves': len(verified),
              'independent_arithmetic_and_model_action_passed': True,
              'uses_original_evaluator': False, 'verified_solves': verified}
    return result


def audit(directory, trace, *, output_name='independent-arithmetic-audit.json'):
    result = verify_rows(read_trace(directory, trace), trace=trace)
    write_json(directory / output_name, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--trace', default='evaluations/baseline.jsonl.gz')
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.trace), indent=2))
