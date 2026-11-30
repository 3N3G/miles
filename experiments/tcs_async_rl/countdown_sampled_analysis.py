"""Validate all fixed-policy sampled runs and compare clustered success rates."""

import argparse
import collections
import hashlib
import itertools
import json
import random
import statistics
from pathlib import Path

from experiments.tcs_async_rl.countdown_sampled_protocol import REPLICAS, RESTARTS, verify
from experiments.tcs_async_rl.countdown_sampled_statistics import paired_intervals, zero_reference
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.toy_finalize_inference import checksum_events, read_trace
from experiments.tcs_async_rl.toy_inference_profiles import (
    COUNTDOWN_COMMON_PROFILE, COUNTDOWN_COMMON_RUNTIME, validate_observed_profile,
)

METRICS = (('solvable_success', 'solved', True), ('correct_give_up', 'gave_up', False),
           ('false_give_up', 'gave_up', True), ('shaped_return', 'reward', None),
           ('cap_fraction', 'capped', None), ('tool_calls', 'calls', None),
           ('invalid_calls', 'invalid', None), ('response_tokens', 'tokens', None))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load(directory):
    config = json.loads((directory/'approved-config.json').read_text())
    verify(config)
    protocol = config['stochastic_validation']
    final = json.loads((directory/'toy-inference-finalization.json').read_text())
    if (final['optimizer_updates'] != 0 or not final['coverage']['all_source_traces_covered']
            or not final['independent_arithmetic']['independent_arithmetic_and_model_action_passed']):
        raise ValueError('Require fully finalized zero-update inference with independently checked actions')
    if protocol['source_policy'] != 'initial_hf' and not final['reload']['published_weight_checksums_equal']:
        raise ValueError('Source policy parameter checksums changed')
    weights = checksum_events(directory)[0]['engine_checksums']
    if protocol['source_policy'] == 'initial_hf':
        from experiments.tcs_async_rl.countdown_sampled_prepare import SOURCES

        original = next(row['engine_checksums'] for row in checksum_events(directory.parent/SOURCES[0])
                        if row['rollout_id'] == -1)
        if weights != original:
            raise ValueError('Fresh initial evaluation differs from the original training initialization')
    parsed = validate_observed_profile(directory, COUNTDOWN_COMMON_PROFILE, COUNTDOWN_COMMON_RUNTIME)
    if any(parsed[key] != config['shared'][key] for key in ('eval_temperature', 'eval_top_p', 'eval_top_k',
                                                         'eval_max_response_len', 'n_samples_per_eval_prompt')):
        raise ValueError('Actual sampling differs from the frozen protocol')
    inputs = {str(row['metadata']['source_row']): row for row in map(json.loads, (directory/'validation.jsonl').read_text().splitlines())}
    rows = read_trace(directory, 'evaluations/baseline.jsonl.gz')
    if len(rows) != len(inputs) or {str(row['metadata']['source_row']) for row in rows} != inputs.keys():
        raise ValueError('Missing or repeated sampled trajectories')
    primary, replay, signatures, tasks = {}, {}, {}, {}
    for row in rows:
        meta = row['metadata']
        original = inputs[str(meta['source_row'])]['metadata']
        for key in ('evaluation_question_id', 'evaluation_component', 'evaluation_restart',
                    'stochastic_replica', 'evaluation_sampling_seed', 'countdown_task'):
            if meta[key] != original[key]:
                raise ValueError('Runtime changed a task or its assigned sampling seed')
        qid = meta['evaluation_question_id']
        task = meta['countdown_task']
        signature = digest({'tokens': row['tokens'][:-row['response_length']], 'label': row['label']})
        if qid in signatures and signatures[qid] != signature:
            raise ValueError('Replicas changed the actual input tokens or labels')
        signatures[qid], tasks[qid] = signature, task
        key = qid, meta['stochastic_replica']
        if meta['evaluation_component'] == 'primary':
            if key in primary:
                raise ValueError('Duplicated primary question/replica')
            primary[key] = {**row['reward'], 'tokens': row['response_length'],
                            'sampling_seed': meta['evaluation_sampling_seed'], 'sample_id': meta['source_row']}
        elif meta['evaluation_component'] == 'replay_control':
            replay[key] = {'tokens_sha256': digest(row['tokens']), 'reward': row['reward'],
                           'sampling_seed': meta['evaluation_sampling_seed'], 'sample_id': meta['source_row']}
        else:
            raise ValueError('Unknown evaluation component')
    qids = {q for q, _ in primary}
    if (len(qids) != protocol['primary_questions'] or len(primary) != len(qids)*REPLICAS
            or len(replay) != protocol['control_questions']*REPLICAS):
        raise ValueError('Primary/control counts differ from the frozen plan')
    metrics = {}
    for name, field, solvable in METRICS:
        metrics[name] = {q: statistics.mean(primary[q, r][field] for r in range(REPLICAS)) for q in qids
                         if solvable is None or (tasks[q]['subsets'] > 0) == solvable}
    sampled = random.Random(20261130+protocol['restart']).sample([row for row in rows
              if row['metadata']['evaluation_component'] == 'primary'], 2)
    examples = [{key: row[key] for key in ('prompt', 'response', 'metadata', 'reward', 'status', 'response_length')}
                for row in sampled]
    return {'run': directory.name, 'source_policy': protocol['source_policy'], 'restart': protocol['restart'],
            'condition': config['condition'], 'allow_give_up': config['condition'] == 'mixed-giveup',
            'evaluation_set': protocol['evaluation_set'], 'metrics': metrics, 'primary': primary, 'replay': replay,
            'input_signatures': signatures, 'tasks': tasks, 'examples': examples,
            'weight_digest': digest(weights),
            'hf': json.loads((directory/'final-publication.json').read_text())}


def group(runs):
    policies = collections.defaultdict(list)
    for row in runs:
        policies[row['source_policy'], row['allow_give_up'], row['evaluation_set']].append(row)
    result = []
    for (source, allow, cohort), values in sorted(policies.items()):
        if len(values) != RESTARTS or {v['restart'] for v in values} != set(range(RESTARTS)):
            raise ValueError('Every fixed policy requires all three evaluation blocks')
        values = sorted(values, key=lambda row: row['restart'])
        first = values[0]
        if any(v['input_signatures'] != first['input_signatures'] or v['weight_digest'] != first['weight_digest']
               or v['tasks'] != first['tasks'] for v in values):
            raise ValueError('Independent engine starts changed policy weights, questions or actual prompts')
        primary_seeds = [item['sampling_seed'] for value in values for item in value['primary'].values()]
        if len(primary_seeds) != len(set(primary_seeds)):
            raise ValueError('Primary samples reused a seed across engine starts')
        replay = []
        for a, b in itertools.combinations(values, 2):
            if a['replay'].keys() != b['replay'].keys():
                raise ValueError('Replay controls changed between engine starts')
            for key in a['replay']:
                left, right = a['replay'][key], b['replay'][key]
                if left['sampling_seed'] != right['sampling_seed']:
                    raise ValueError('Matched-seed replay control seeds changed')
                replay.append({'question_id': key[0], 'replica': key[1], 'blocks': [a['restart'], b['restart']],
                               'exact_tokens_equal': left['tokens_sha256'] == right['tokens_sha256'],
                               'solve_equal': left['reward']['solved'] == right['reward']['solved'],
                               'reward_equal': left['reward'] == right['reward']})
        metrics = {name: {v['restart']: v['metrics'][name] for v in values} for name, _, _ in METRICS}
        unstable = [key for key in first['replay'] if len({v['replay'][key]['reward']['solved'] for v in values}) > 1]
        result.append({'source_policy': source, 'allow_give_up': allow, 'evaluation_set': cohort,
                       'condition': first['condition'], 'blocks': values, 'metrics': metrics,
                       'absolute': {name: paired_intervals(zero_reference(items), items) for name, items in metrics.items()},
                       'replay': {'matched_seed_trajectories': len(first['replay']),
                                  'trajectories_with_solve_disagreement_across_starts': len(unstable),
                                  'unique_control_questions': len({key[0] for key in first['replay']}),
                                  'questions_with_solve_disagreement_across_starts': len({key[0] for key in unstable}),
                                  'paired_comparisons': len(replay), 'paired_comparisons_are_independent': False,
                                  'changed_token_pairs': sum(not r['exact_tokens_equal'] for r in replay),
                                  'changed_solve_pairs': sum(not r['solve_equal'] for r in replay), 'pairs': replay},
                       'input_signatures': first['input_signatures'], 'tasks': first['tasks']})
    return result


def compare(policies):
    initial = {(p['allow_give_up'], p['evaluation_set']): p for p in policies if p['source_policy'] == 'initial_hf'}
    if len(initial) != sum(p['source_policy'] == 'initial_hf' for p in policies):
        raise ValueError('Duplicated initial reference for a tool/data condition')
    results = []
    for policy in policies:
        if policy['source_policy'] == 'initial_hf':
            continue
        baseline = initial[policy['allow_give_up'], policy['evaluation_set']]
        if policy['input_signatures'] != baseline['input_signatures'] or policy['tasks'] != baseline['tasks']:
            raise ValueError('Baseline and trained policy have different actual inputs')
        results.append({'source_policy': policy['source_policy'], 'evaluation_set': policy['evaluation_set'],
                        'initial_baseline': [row['run'] for row in baseline['blocks']],
                        'comparisons': {name: paired_intervals(baseline['metrics'][name], policy['metrics'][name])
                                        for name, _, _ in METRICS}})
    return results


def changed_examples(policies, runs):
    """Choose uniformly within outcome-change categories, not as typical answers."""
    initial = {(p['allow_give_up'], p['evaluation_set']): p for p in policies if p['source_policy'] == 'initial_hf'}
    selections = []
    rng = random.Random(20261130)
    for policy in policies:
        if policy['source_policy'] == 'initial_hf':
            continue
        baseline = initial[policy['allow_give_up'], policy['evaluation_set']]
        candidates = {'correction': [], 'regression': [], 'correct_give_up': [], 'false_give_up': []}
        for before, after in zip(baseline['blocks'], policy['blocks'], strict=True):
            for key in sorted(after['primary']):
                a, b = before['primary'][key], after['primary'][key]
                solvable = policy['tasks'][key[0]]['subsets'] > 0
                pair = {'before_run': before['run'], 'after_run': after['run'],
                        'before_sample': a['sample_id'], 'after_sample': b['sample_id'],
                        'question_id': key[0], 'restart': after['restart'], 'replica': key[1]}
                if solvable and a['solved'] != b['solved']:
                    candidates['correction' if b['solved'] else 'regression'].append(pair)
                if b['gave_up']:
                    candidates['false_give_up' if solvable else 'correct_give_up'].append(pair)
        for category, values in candidates.items():
            selections.append({'source_policy': policy['source_policy'], 'category': category,
                               'eligible_pairs': len(values), 'pair': rng.choice(values) if values else None})
    needed = collections.defaultdict(set)
    for row in selections:
        if row['pair']:
            for side in ('before', 'after'):
                needed[row['pair'][side+'_run']].add(row['pair'][side+'_sample'])
    examples = {}
    for run, sample_ids in needed.items():
        for row in read_trace(runs/run, 'evaluations/baseline.jsonl.gz'):
            sample = row['metadata']['source_row']
            if sample in sample_ids:
                examples[run+'::'+sample] = {k: row[k] for k in
                    ('prompt', 'response', 'metadata', 'reward', 'status', 'response_length')}
    return {'seed': 20261130, 'selection': 'Uniform within each named outcome category. Conditional examples are not typical performance estimates.',
            'selections': selections, 'raw_examples': examples}


def condition_contrasts(policies):
    from experiments.tcs_async_rl.countdown_sampled_prepare import SOURCES

    selected = {p['source_policy']: p for p in policies if p['source_policy'] != 'initial_hf'}
    if set(selected) != set(SOURCES):
        return []
    definitions = [('CISPO minus GRPO, '+label, a, b) for label, a, b in
                   [('solvable', 0, 1), ('mixed', 2, 3), ('mixed with give-up', 4, 5), ('solvable with standardization', 6, 7)]]
    definitions += [('Mixed minus solvable, '+label, a, b) for label, a, b in [('GRPO', 0, 2), ('CISPO', 1, 3)]]
    definitions += [('Give-up tool minus check-only mixed, '+label, a, b) for label, a, b in [('GRPO', 2, 4), ('CISPO', 3, 5)]]
    definitions += [('Standardization minus disabled, '+label, a, b) for label, a, b in [('GRPO', 0, 6), ('CISPO', 1, 7)]]
    result = []
    for name, a, b in definitions:
        before, after = selected[SOURCES[a]], selected[SOURCES[b]]
        if before['tasks'] != after['tasks']:
            raise ValueError('Condition contrast changed original questions')
        result.append({'name': name, 'before_source_policy': SOURCES[a], 'after_source_policy': SOURCES[b],
                       'comparisons': {metric: paired_intervals(before['metrics'][metric], after['metrics'][metric])
                                       for metric, _, _ in METRICS}})
    return result


def portable_policy(policy):
    result = {k: v for k, v in policy.items() if k != 'blocks'}
    result['blocks'] = [{k: v for k, v in block.items() if k not in ('primary', 'replay', 'tasks')}
                        for block in policy['blocks']]
    return result


def verify_complete_suite(policies):
    from experiments.tcs_async_rl.countdown_sampled_prepare import SOURCES

    cohorts = {p['evaluation_set'] for p in policies}
    learned = {p['source_policy'] for p in policies if p['source_policy'] != 'initial_hf'}
    if cohorts == {'development'}:
        if len(policies) != 10 or learned != set(SOURCES):
            raise ValueError('Complete development comparison requires all eight policies and both tool baselines')
    elif cohorts == {'protected'}:
        if len(policies) != 2 or len(learned) != 1 or not learned.issubset(SOURCES):
            raise ValueError('Protected evaluation permits one frozen selected policy and its baseline')
    else:
        raise ValueError('Keep development and protected evaluation analyses separate')


def plots(comparisons, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for metric, label, scale in [('solvable_success', 'Sampled solve-rate gain (percentage points)', 100),
                                  ('shaped_return', 'Mean shaped-return change', 1),
                                  ('cap_fraction', 'Cap-rate change (percentage points)', 100),
                                  ('correct_give_up', 'Correct give-up-rate change (percentage points)', 100),
                                  ('false_give_up', 'False give-up-rate change (percentage points)', 100)]:
        fig, ax = plt.subplots(figsize=(11, max(4, .6*len(comparisons))), layout='constrained')
        for index, row in enumerate(comparisons):
            value = row['comparisons'][metric]
            lo, hi = value['crossed_question_block_bootstrap_95_interval']
            x = value['change']
            ax.errorbar(scale*x, index, xerr=[[scale*(x-lo)], [scale*(hi-x)]], marker='o', capsize=4,
                        color='#D55E00' if '-cispo-' in row['source_policy'] else '#0072B2')
        labels = [row['source_policy'].removeprefix('toy-cd-4b-').rsplit('-s1701-', 1)[0] for row in comparisons]
        ax.axvline(0, color='black', linewidth=.8)
        ax.set(yticks=range(len(comparisons)), yticklabels=labels, xlabel=label,
               title='95% crossed question/evaluation-block bootstrap; one training seed')
        ax.grid(axis='x', alpha=.2)
        for extension in ('png', 'pdf'):
            fig.savefig(output/f'{metric}-gains.{extension}', dpi=180)
        plt.close(fig)


def contrast_plot(contrasts, output):
    if not contrasts:
        return
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 7), layout='constrained')
    for index, row in enumerate(contrasts):
        value = row['comparisons']['solvable_success']
        lo, hi = value['crossed_question_block_bootstrap_95_interval']
        x = value['change']
        ax.errorbar(100*x, index, xerr=[[100*(x-lo)], [100*(hi-x)]], marker='o', capsize=4, color='#0072B2')
    ax.axvline(0, color='black', linewidth=.8)
    ax.set(yticks=range(len(contrasts)), yticklabels=[row['name'] for row in contrasts],
           xlabel='Sampled solve-rate contrast (percentage points)',
           title='95% crossed question/evaluation-block intervals; one training seed')
    ax.grid(axis='x', alpha=.2)
    for extension in ('png', 'pdf'):
        fig.savefig(output/f'condition-contrast-gains.{extension}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.directory:
        rows.append(load(path))
        print('Validated sampled source', path.name, flush=True)
    policies = group(rows)
    verify_complete_suite(policies)
    comparisons = compare(policies)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'analysis.json', {'policies': [portable_policy(p) for p in policies],
                                           'comparisons': comparisons, 'significance_claims': False,
                                           'condition_contrasts': condition_contrasts(policies),
                                           'training_seed_uncertainty_measured': False})
    write_json(args.output/'changed-outcome-examples.json', changed_examples(policies, args.directory[0].parent))
    plots(comparisons, args.output)
    contrast_plot(condition_contrasts(policies), args.output)
    print(json.dumps([{k: v for k, v in row.items() if k != 'comparisons'} |
                      {'solve': row['comparisons']['solvable_success']} for row in comparisons]))
