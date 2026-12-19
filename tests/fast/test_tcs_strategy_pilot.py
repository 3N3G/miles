import hashlib
import json
import subprocess
from unittest.mock import Mock

import pytest

from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.notify_thread import notify
from experiments.tcs_async_rl.rl_smoke import resolved_args, validate_judge_qualification
from experiments.tcs_async_rl.strategy_checkpoint import check_match, matches_wandb_closure, read, verify_source
from experiments.tcs_async_rl.strategy_pilot import HERE, headings, write_once
from experiments.tcs_async_rl.strategy_storage_wake import check as check_storage_wake


def test_approved_strategy_configs(tmp_path):
    manifest = json.loads((HERE / "evidence/strategy_panels_20261213.json").read_text())
    split = manifest["keys"]
    train = set(split["history"] + split["fresh"])
    assert len(train) == 174
    assert len(split["fit"]) == 16 and set(split["fit"]) < train
    assert not train.intersection(split["validation"])
    assert len(split["validation"]) == 64 and set(split["validation"]) == set(manifest["validation_central_item"])
    assert len(set(manifest["blind_pairs"])) == 16 and set(manifest["blind_pairs"]) < set(split["validation"])
    for kind, name, hours in (
        ("screen", "checkpoint_screen_strategy_before_v1.json", 16),
        ("train", "rl_strategy_v1.json", 96),
    ):
        config, training = load_configs(HERE / name)
        validate_judge_qualification(config, HERE)
        assert config["dataset_sha256"] == manifest["bundles"][kind]["sha256"]
        assert config["scope"]["heldout_reads"] == 0 and "heldout_evaluation" not in config["dataset_contract"]
        assert config["scope"]["maximum_gpu_hours"] == hours
        args, _ = resolved_args(config, training, work_dir=tmp_path, run_dir=tmp_path, run_id="check")
        assert args["global_batch_size"] == 128 == args["rollout_batch_size"] * args["n_samples_per_prompt"]
        assert args["async_max_concurrent_samples"] == 168 == 3 * args["sglang_max_running_requests"]
        assert args["rollout_max_response_len"] == 90000 and args["apply_chat_template_kwargs"]["enable_thinking"]
        assert config["artifact_archive"]["raw_before_grading"]
        if kind == "screen":
            assert config["scope"]["optimizer_updates"] == 0 and "resume" not in config
            assert args["seed"] == args["rollout_seed"] == 20261213
            assert args["n_samples_per_eval_prompt"] == 8
        else:
            assert config["resource_stop"]["walltime_margin_seconds"] == 7200
            assert args["seed"] == args["rollout_seed"] == 20261124


def test_rubric_item_and_frozen_write(tmp_path):
    assert headings({"rubric": "1. [3 pts] Main step\n2. [4 pts] Other"}) == {1: "Main step", 2: "Other"}
    path = tmp_path / "immutable.json"
    write_once(path, {"a": 1})
    with pytest.raises(ValueError, match="changed"):
        write_once(path, {"a": 2})


def test_baseline_notification_names_next_phase(tmp_path):
    meta = {"job_id": "1", "session_uuid": "owner"}
    write_once(tmp_path / "submission.json", meta)
    write_once(
        tmp_path / "thread-notification-config.json",
        {**meta, "thread_id": "owner", "completion_enabled": True, "kind": "strategy_before"},
    )
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "Queued message event-1 for thread owner.\n", ""))
    assert notify(tmp_path, {"state": "COMPLETED"}, event="completion", invoke=run)["status"] == "queued"
    assert "strategy baseline" in run.call_args.args[0][-2]


def test_strategy_space_wake_uses_one_read_only_check_and_only_alerts_once(tmp_path):
    audit = json.loads((HERE / "evidence/strategy_before_20261218.json").read_text())
    baseline = tmp_path / "runs" / audit["run"]
    baseline.mkdir(parents=True)
    meta = {key: audit[key] for key in ("session_uuid", "job_id")}
    write_once(baseline / "submission.json", meta)
    owner = {**meta, "thread_id": meta["session_uuid"], "kind": "strategy_before", "completion_enabled": True}
    config = baseline / "thread-notification-config.json"
    write_once(config, owner)
    minimum = audit["amd"]["required_bytes"]
    run = Mock(
        side_effect=[
            subprocess.CompletedProcess([], 0, response, "")
            for response in [str(minimum - 1), "staged", str(minimum), "Queued"]
        ]
    )
    assert check_storage_wake(tmp_path, invoke=run) == "waiting for AMD storage"
    assert check_storage_wake(tmp_path, invoke=run) == "already staged"
    assert run.call_count == 2
    assert check_storage_wake(tmp_path, invoke=run) == "storage notification attempted"
    assert check_storage_wake(tmp_path, invoke=run) == "already handled"
    assert run.call_count == 4
    for probe in run.call_args_list[:3]:
        assert probe.args[0][0] == "ssh" and "df -B1" in probe.args[0][-1]
    assert run.call_args.args[0][:4] == ["codex", "queue", "--thread", meta["session_uuid"]]
    config.write_text(json.dumps({**owner, "thread_id": "other"}))
    with pytest.raises(ValueError, match="owner has changed"):
        check_storage_wake(tmp_path, invoke=run)


def test_interrupted_strategy_screen_matches_baseline(tmp_path):
    before, _ = load_configs(HERE / "checkpoint_screen_strategy_before_bedrock_v1.json")
    after, training = load_configs(HERE / "checkpoint_screen_strategy_after_bedrock_v1.json")
    audit = read(HERE / "evidence/strategy_terminal_20261219.json")
    validate_judge_qualification(after, HERE)
    check_match(after, before, audit)
    assert after["evaluation_only"] and after["scope"]["optimizer_updates"] == after["scope"]["heldout_reads"] == 0
    assert after["resume"]["iteration"] == 14
    args, _ = resolved_args(after, training, work_dir=tmp_path, run_dir=tmp_path, run_id="check")
    assert args["load"] == after["resume"]["checkpoint_root"]
    assert args["reset_rollout_state"] and args["n_samples_per_eval_prompt"] == 8
    for change in ({"resume": {**after["resume"], "iteration": 13}}, {"overrides": {**after["overrides"], "seed": 2}}):
        with pytest.raises(ValueError, match="differs"):
            check_match({**after, **change}, before, audit)


def test_failure_checkpoint_needs_both_complete_restores(tmp_path):
    audit = read(HERE / "evidence/strategy_terminal_20261219.json")
    terminal = audit["terminal"]
    run = tmp_path / audit["run"]
    receipts = run / "gcs-receipts"
    receipts.mkdir(parents=True)
    state = run / "handoff-state.json"
    state.write_text(json.dumps({"phase": "finalizing"}))
    with pytest.raises(ValueError, match="finalization"):
        verify_source(run, audit)
    files = {
        "submission.json": terminal["original_submission"],
        "runtime-acceptance.json": {
            "runtime_acceptance_passed": False,
            "completed_updates": 15,
            "training": {"valid_updates": [[step, 0, 0] for step in range(15)]},
            "checks": {"finite_step_metrics": True, "no_skipped_updates": True},
        },
        "checkpoint-inventory.json": terminal["checkpoint"],
        "scorer-drained.json": terminal["scorer_drained"],
        "wandb-live-metrics.json": terminal["wandb_closure"],
    }
    for name, data in files.items():
        write_once(run / name, data)

    def snapshot(stage, filename, hashes, generation):
        digest = "d" * 64
        item = {
            "id": stage,
            "run": run.name,
            "stage": stage,
            "expected_files": {name: row["size"] for name, row in hashes.items()},
        }
        data = {
            "item": item,
            "restore_verified": True,
            "tar_sha256": digest,
            "files": hashes,
            "restored_file_count": len(hashes),
            "restored_file_bytes": sum(item["expected_files"].values()),
            "receipt": f"gs://cmu-gpucloud-geney/research-artifacts/miles/{run.name}/{stage}/{digest}.tar#{generation}",
        }
        write_once(receipts / f"{stage}.verified.json", data)
        write_once(run / filename, data)
        return data["receipt"]

    weights = {name: {"size": size, "sha256": "f" * 64} for name, size in audit["source_tree_inventory"].items()}
    weights["latest_checkpointed_iteration.txt"]["sha256"] = hashlib.sha256(b"14").hexdigest()
    source = snapshot("weights", "final-gcs-weights.json", weights, 123)
    results = {
        p.name: {"size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in run.glob("*.json")
    }
    receipt = snapshot("results", "archive-publication.json", results, 124)
    state.write_text(
        json.dumps(
            {
                "phase": "finished",
                "job_id": audit["job_id"],
                "status": "FAILED",
                "runtime_acceptance_passed": False,
                "gcs_results": receipt,
            }
        )
    )
    assert verify_source(run, audit) == {"weights": source, "results": receipt}
    (receipts / "weights.verified.json").write_text("{}")
    with pytest.raises(ValueError, match="weights restore"):
        verify_source(run, audit)


def test_strategy_final_notification_stops_after_paired_validation(tmp_path):
    meta = {"job_id": "1", "session_uuid": "owner"}
    write_once(tmp_path / "submission.json", meta)
    write_once(
        tmp_path / "thread-notification-config.json",
        {**meta, "thread_id": "owner", "completion_enabled": True, "kind": "strategy_after"},
    )
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "Queued message event-2 for thread owner.\n", ""))
    assert notify(tmp_path, {"state": "COMPLETED"}, event="completion", invoke=run)["status"] == "queued"
    message = run.call_args.args[0][-2]
    assert "iteration 14" in message and "64 validation papers" in message and "No extra training" in message


def test_strategy_exit_requires_explicit_failure_checkpoint_decision(tmp_path):
    from experiments.tcs_async_rl.finalization_notify import deliver

    meta = {"job_id": "1", "session_uuid": "owner"}
    write_once(tmp_path / "submission.json", meta)
    write_once(
        tmp_path / "thread-notification-config.json", {**meta, "thread_id": "owner", "kind": "strategy_training"}
    )
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "queued", ""))
    deliver(tmp_path, invoke=run)
    message = run.call_args.args[0][-2]
    assert "explicit researcher decision" in message and "exact failure checkpoint" in message
    assert "full restores of weights then results" in message and "prior submissions" in message


def test_wandb_closure_after_results_archive_retry():
    original = read(HERE / "evidence/strategy_terminal_20261219.json")["terminal"]["wandb_closure"]
    later = {**original, "judge_ledger_quiet_seconds": original["judge_ledger_quiet_seconds"] + 60}
    assert matches_wandb_closure(later, original)
    for key, bad in (("judge_ledger_quiet_seconds", 1), ("judge_ledger_quiet_seconds", float("inf")),
                     ("wandb_state", "running"), ("verified_points", 14), ("native_metrics_sha256", "changed"),
                     ("judge_attempts_without_receipts", 1), ("finalization_pending", True)):
        assert not matches_wandb_closure({**later, key: bad}, original)


def test_strategy_blind_packets_keep_empty_finals_and_hide_scores():
    from experiments.tcs_async_rl.strategy_blind_pairs import blind_orders, select_indices

    plan = read(HERE / "evidence/strategy_panels_20261213.json")
    selected = select_indices(plan)
    assert len(selected) == 16
    assert all(plan["keys"]["validation"][i // 8] == k for k, i in selected.items())
    assert not set(plan["keys"]["fit"]).intersection(selected)
    keys = list(selected)
    questions = {k: {"problem": k, "answer": "reference", "rubric": "criterion", "score": 3} for k in keys}
    focus = {"index": 1, "rubric_sha256": hashlib.sha256(b"criterion").hexdigest()}
    partial = {"blind_pairs": keys, "validation_central_item": dict.fromkeys(keys, focus)}
    answers = [dict.fromkeys(keys, ""), dict.fromkeys(keys, "attempt")]
    flips = {k: i % 2 for i, k in enumerate(keys)}
    first, second = blind_orders(questions, partial, answers, flips)
    for i, (a, b) in enumerate(zip(first, reversed(second), strict=True)):
        assert set(a) == {"question", "reference", "rubric", "central_item", "A", "B"}
        assert a["question"] == b["question"] == keys[i]
        assert a["A"] == b["B"] == answers[i % 2][keys[i]]
        assert a["B"] == b["A"] == answers[1 - i % 2][keys[i]]


def test_strategy_comparison_cannot_pool_fit_or_drop_partial_groups():
    from experiments.tcs_async_rl.strategy_comparison import compare, panel_changes

    validation = list(range(64))
    fit = list(range(64, 80))
    panel = {"keys": {"validation": validation, "fit": fit}, "screen_seed": 20261213}
    questions = {k: {"paper_id": k} for k in validation + fit}
    exposure = {k: int(k != 64) for k in fit}

    def group(high):
        return [
            dict(score=high if j == 0 else 0, central_points=0, tokens=20, final_chars=5, capped=j == 0)
            for j in range(8)
        ]

    before = {k: group(0) for k in questions}
    after = {k: group(1 if k < 64 else 0 if k == 64 else 7) for k in questions}
    result = compare(panel, before, after, questions, exposure)
    stats = result["validation"]["stats"]
    assert stats["primary"]["change"] == 1 / 8
    assert stats["primary"]["paired_question_bootstrap_95_interval"] == [1 / 8, 1 / 8]
    assert stats["trained"]["completed_mean"] == stats["trained"]["points_above_first"] == 0
    assert stats["trained"]["positive"] == 64
    assert result["fit"]["stats"]["change"] == 105 / 128
    assert result["fit"]["stats"]["consumed_only"]["change"] == 7 / 8
    questions[8]["paper_id"] = 7
    with pytest.raises(ValueError, match="64 different"):
        compare(panel, before, after, questions, exposure)
    after[5].pop()
    with pytest.raises(ValueError, match="eight answers"):
        panel_changes(validation, before, after)


def test_strategy_matched_effect_reproduces_from_questions():
    from experiments.tcs_async_rl.strategy_comparison import illustrative_indices
    from experiments.tcs_async_rl.toy_countdown_stochastic_analysis import paired_change

    plan = read(HERE / "evidence/strategy_panels_20261213.json")
    result = read(HERE / "evidence/strategy_comparison_20261219.json")
    first = result["validation"]["by_question"]
    assert set(first) == set(plan["keys"]["validation"])
    assert set(result["fit"]["by_question"]) == set(plan["keys"]["fit"])
    assert [r["index"] for r in result["proof_pairs"]] + [result["fit_example"]] == illustrative_indices(plan)
    effect = paired_change(
        {k: row["original"] for k, row in first.items()},
        {k: row["trained"] for k, row in first.items()},
        seed=plan["screen_seed"],
        resamples=10000,
    )
    assert effect == result["validation"]["stats"]["primary"]
    assert len({q["paper"] for q in first.values()}) == 64
    assert all(row["optimizer_visits"] == 0 for row in first.values())
    for name in ("validation", "fit"):
        stats = result[name]["stats"]
        for arm in ("original", "trained"):
            group = stats[arm]
            assert sum(group["scores_0_through_7"]) == group["answers"] == group["questions"] * 8
            assert sum(i * count for i, count in enumerate(group["scores_0_through_7"])) == group["total"]
