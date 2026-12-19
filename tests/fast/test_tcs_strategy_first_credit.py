import pytest

from experiments.tcs_async_rl.strategy_first_credit import describe, threshold


def test_singleton_crossing_is_neither_a_repeat_nor_two_points():
    zero = [0] * 8
    one = [1] + zero[1:]
    two = [2] + zero[1:]
    groups = [(zero, one), (one, zero), (zero, [1, 1] + zero[2:]), (one, two), (zero, zero)]
    assert threshold(groups, 1, 1) == dict(minimum=1, repeats=1, original=2, trained=3, lost=1, gained=2, neither=1)
    assert threshold(groups, 1, 2)["gained"] == 1
    assert threshold(groups, 2, 1)["gained"] == 1
    assert threshold(groups, 3, 1)["neither"] == 5


def test_mismatched_means_and_incomplete_groups_fail():
    for group in ([0] * 7, [1] * 8):
        side = {"x": [{"score": score} for score in group]}
        with pytest.raises(ValueError, match="Incomplete group"):
            describe(["x"], {"x": {"original": 0, "trained": 0}}, side, side, {})
