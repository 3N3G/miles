"""Paired original-question and crossed evaluation-block bootstrap intervals."""

import math

BOOTSTRAP_SEED = 20261130
BOOTSTRAP_RESAMPLES = 10000


def paired_question_interval(before, after, *, seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES):
    """Conditional question uncertainty for an explicitly incomplete engine snapshot."""
    import numpy as np

    questions = sorted(before)
    if not questions or set(before) != set(after):
        raise ValueError('Require the same nonempty original questions')
    a = np.array([before[q] for q in questions], dtype=float)
    b = np.array([after[q] for q in questions], dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite sampled outcomes')
    draws = np.random.default_rng(seed).integers(len(questions), size=(resamples, len(questions)))
    values = (b-a)[draws].mean(axis=1)
    return {'questions': len(questions), 'before_mean': float(a.mean()), 'after_mean': float(b.mean()),
            'change': float((b-a).mean()), 'paired_question_bootstrap_95_interval': np.quantile(values, [.025,.975]).tolist(),
            'bootstrap_seed': seed, 'resamples': resamples, 'evaluation_blocks': 1,
            'restart_uncertainty_measured': False, 'training_seed_uncertainty_measured': False,
            'interim_conditional_on_first_engine_block': True}


def paired_intervals(before, after, *, seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES):
    import numpy as np

    if set(before) != {0, 1, 2} or before.keys() != after.keys():
        raise ValueError('Require three matched independent evaluation blocks')
    questions = sorted(before[0])
    if not questions or any(set(row) != set(questions) for group in (before, after) for row in group.values()):
        raise ValueError('Pair the same nonempty original questions in every block')
    a = np.array([[before[block][q] for q in questions] for block in range(3)], dtype=float)
    b = np.array([[after[block][q] for q in questions] for block in range(3)], dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite sampled outcomes')
    gains = b-a
    rng = np.random.default_rng(seed)
    qi = rng.integers(len(questions), size=(resamples, len(questions)))
    bi = rng.integers(3, size=(resamples, 3))
    question_boot = gains.mean(axis=0)[qi].mean(axis=1)
    crossed_boot = gains[bi[:, :, None], qi[:, None, :]].mean(axis=(1, 2))
    return {'questions': len(questions), 'evaluation_blocks': 3,
            'before_mean': float(a.mean()), 'after_mean': float(b.mean()), 'change': float(gains.mean()),
            'paired_question_bootstrap_95_interval': np.quantile(question_boot, [.025, .975]).tolist(),
            'crossed_question_block_bootstrap_95_interval': np.quantile(crossed_boot, [.025, .975]).tolist(),
            'per_block_before': a.mean(axis=1).tolist(), 'per_block_after': b.mean(axis=1).tolist(),
            'per_block_changes': gains.mean(axis=1).tolist(), 'bootstrap_seed': seed, 'resamples': resamples,
            'uncertainty_unit': 'Original questions and three paired evaluation blocks. Two primary answers averaged within each block/question.',
            'training_seed_uncertainty_measured': False}


def zero_reference(blocks):
    if any(not math.isfinite(value) for row in blocks.values() for value in row.values()):
        raise ValueError('Nonfinite policy metric')
    return {block: {question: 0. for question in row} for block, row in blocks.items()}
