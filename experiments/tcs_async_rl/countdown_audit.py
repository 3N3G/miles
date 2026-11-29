"""Check fresh split separation, exact labels, witnesses and simple baselines."""

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from experiments.tcs_async_rl.countdown_env import CountdownEpisode, format_input
from experiments.tcs_async_rl.countdown_math import evaluate, solve, solving_subsets
from experiments.tcs_async_rl.countdown_prepare import stratum, task_key
from experiments.tcs_async_rl.gsm8k_artifacts import write_json


def random_expression(numbers, rng):
    items = [(value, str(value)) for value in rng.sample(numbers, 4)]
    while len(items) > 1:
        a, ea = items.pop(rng.randrange(len(items)))
        b, eb = items.pop(rng.randrange(len(items)))
        options = [(a+b, f"({ea}+{eb})"), (a*b, f"({ea}*{eb})")]
        if a > b:
            options.append((a-b, f"({ea}-{eb})"))
        if b > a:
            options.append((b-a, f"({eb}-{ea})"))
        if a % b == 0:
            options.append((a//b, f"({ea}/{eb})"))
        if b % a == 0:
            options.append((b//a, f"({eb}/{ea})"))
        items.append(rng.choice(options))
    return items[0][1]


def audit(directory):
    load = lambda name: [json.loads(line) for line in (directory/name).read_text().splitlines()]
    train, dev = load('train-mixed.jsonl'), load('development-mixed.jsonl')
    protected = {task_key(row) for path in (directory/'protected-eval').glob('*.jsonl')
                 for row in load(str(path.relative_to(directory)))}
    train_keys, dev_keys = {task_key(row) for row in train}, {task_key(row) for row in dev}
    if (len(train_keys) != 3200 or len(dev_keys) != 512 or len(protected) != 146
            or train_keys & dev_keys or (train_keys | dev_keys) & protected):
        raise ValueError("Fresh data counts, uniqueness or protected split separation failed")
    rng = random.Random(20261129)
    controls = []
    for band in ('b0_easy','b1_4-7','b2_2-3','b3_1','impossible'):
        row = rng.choice([r for r in train if r['band'] == band])
        actual = len(solving_subsets(row['numbers'], int(row['target'])))
        if actual != row['subsets']:
            raise ValueError('Generator label differs from fresh exact enumeration')
        expression = solve(row['numbers'], int(row['target'])) if actual else None
        episode = CountdownEpisode(row, allow_give_up=True)
        if actual:
            if not expression or evaluate(expression,row['numbers'])[:2] != (int(row['target']),None):
                raise ValueError('Witness ceiling failed')
            episode.step('check',{'expression':expression})
        else:
            episode.step('give_up',{})
        controls.append({'task':row,'expression':expression,'result':episode.finish(),
                         'formatted_input':format_input(row,allow_give_up=True,split='train')})
    random_results = []
    for row in dev:
        episode = CountdownEpisode(row,allow_give_up=False)
        while episode.outcome is None:
            expression = random_expression(row['numbers'],rng)
            episode.step('check',{'expression':expression})
        random_results.append({'id':row['id'],'result':episode.finish(),'transcript':episode.transcript})
    write_json(directory/'random-expression-baseline.json',random_results)
    always = []
    for row in dev:
        episode=CountdownEpisode(row,allow_give_up=True)
        episode.step('give_up',{})
        always.append(episode.finish())
    result={'passed':True,'train_rows':len(train),'development_rows':len(dev),'protected_pairs':len(protected),
            'train_development_overlap':len(train_keys&dev_keys),'protected_overlap':len((train_keys|dev_keys)&protected),
            'train_bands':dict(collections.Counter(r['band'] for r in train)),
            'development_bands':dict(collections.Counter(r['band'] for r in dev)),
            'impossible_strata':{split:{str(k):n for k,n in collections.Counter(
                stratum(r) for r in rows if r['subsets']==0).items()} for split,rows in (('train',train),('development',dev))},
            'random_40_calls':{'solvable_solved':sum(r['result']['solved'] for r in random_results),
                               'solvable_questions':384,'all_questions':512,
                               'mean_return':sum(r['result']['reward'] for r in random_results)/len(dev)},
            'always_give_up':{'solvable_solved':0,'correct_impossible_give_up':128,
                              'false_solvable_give_up':384,'mean_return':sum(r['reward'] for r in always)/len(dev)},
            'controls':controls,'random_baseline_sha256':hashlib.sha256((directory/'random-expression-baseline.json').read_bytes()).hexdigest()}
    write_json(directory/'data-audit.json',result)
    print(json.dumps({key:value for key,value in result.items() if key not in ('controls','impossible_strata')},indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    audit(parser.parse_args().directory)
