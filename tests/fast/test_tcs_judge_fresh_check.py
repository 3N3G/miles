"""Protect paired prompt selection and uncertainty estimates without paid calls."""

from experiments.tcs_async_rl.judge_fresh_check import cluster_intervals, select_candidate


def test_complete_tie_keeps_original_prompt():
    row = {"passes_observed_gate": True, "exact_score_agreement": .95, "mean_absolute_score_error": .05}
    assert not select_candidate({"reference_v5": row, "reference_v6": row}, [{"passed": True}])


def test_better_prompt_still_needs_gate_and_controls():
    old = {"exact_score_agreement": .85, "mean_absolute_score_error": .3}
    new = {"passes_observed_gate": True, "exact_score_agreement": .95, "mean_absolute_score_error": .1}
    metrics = {"reference_v5": old, "reference_v6": new}
    assert select_candidate(metrics, [{"passed": True}])
    assert not select_candidate(metrics, [{"passed": False}])
    assert not select_candidate({**metrics, "reference_v6": {**new, "passes_observed_gate": False}}, [])


def test_question_bootstrap_preserves_pairing():
    rows = [{"question_key": q, "exact_score_match": value, "item_agreement": value,
             "absolute_score_error": 1 - value} for q, value in (("a", 0), ("a", 1), ("b", 1))]
    result = cluster_intervals({m: {"cases": rows} for m in ("reference_v5", "reference_v6")}, draws=100)
    assert result["paired_v6_minus_v5_exact_agreement"] == [0, 0]
    assert result["questions"] == 2
    assert result["methods"]["reference_v5"] == result["methods"]["reference_v6"]
