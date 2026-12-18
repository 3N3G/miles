import json
import subprocess
from unittest.mock import Mock

import pytest

from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.notify_thread import notify
from experiments.tcs_async_rl.rl_smoke import resolved_args, validate_judge_qualification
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
