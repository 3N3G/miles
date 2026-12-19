import pytest

from experiments.tcs_async_rl.strategy_progress import complete_passes, remaining_minutes, summarize

QUESTIONS = {"a": {"difficulty": "hard", "paper_id": "1"}, "b": {"difficulty": "hard", "paper_id": "2"}, "c": {"difficulty": "medium", "paper_id": "3"}}


def scan(start, levels):
    rows = []
    for epoch, (hard, medium) in enumerate(levels, start):
        for q, key in enumerate(QUESTIONS):
            group = 3 * epoch + q
            rows.extend(dict(group_index=group, question_key=key, sample_index=8 * group + i, score=medium if key == "c" else hard, status="completed", response_length=50) for i in range(8))
    return dict(graded_answers=len(rows), errors=[], rows=rows)


def test_whole_minutes_include_failed_attempt_and_never_round_up():
    assert remaining_minutes(13438, 29760) == 720
    assert remaining_minutes(13438, 29763) == 719
    assert remaining_minutes(13438, 29760, 43200) == 0
    with pytest.raises(ValueError):
        remaining_minutes(13438, 0)


def test_two_matching_passes_per_window_include_zeros_and_saturation():
    first = scan(0, [(0, 7)] * 2)
    live = scan(3, [(7, 0)] * 2)
    result = summarize(QUESTIONS, {"first": first, "live": live})
    assert result["windows"][0]["passes"] == [0, 1, 3, 4]
    assert result["windows"][0]["raw_reward"]["change"] == 7
    assert result["action"] == "check_proofs_and_operational_gates"


def test_neither_medium_gains_nor_one_point_only_trigger_extension():
    first = scan(0, [(0, 0)] * 2)
    assert not summarize(QUESTIONS, {"v1": first, "v2": scan(2, [(2, 0)])})["windows"]
    for hard in (0, 1):
        result = summarize(QUESTIONS, {"v1": first, "v2": scan(2, [(hard, 7)] * 2)})
        assert result["action"] == "insufficient_evidence_to_extend"
    live = scan(2, [(0, 7)] * 3)
    assert summarize(QUESTIONS, {"v1": first, "v2": live})["action"] == "review_for_early_save"


def test_duplicate_samples_and_corrupt_grades_do_not_count():
    one = scan(0, [(0, 0)])
    one["rows"].pop()
    one["graded_answers"] -= 1
    assert complete_passes(one, QUESTIONS) == {}
    for field, value in (("sample_index", 1), ("score", 0.5), ("status", "aborted")):
        invalid = scan(0, [(0, 0)])
        invalid["rows"][0][field] = value
        with pytest.raises(ValueError):
            complete_passes(invalid, QUESTIONS)
    with pytest.raises(ValueError, match="overlap"):
        summarize(QUESTIONS, {"first": scan(0, [(2, 0)]), "live": scan(0, [(2, 0)])})
