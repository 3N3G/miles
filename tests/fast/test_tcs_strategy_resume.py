import json
from pathlib import Path

from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.rl_smoke import initial_optimizer_updates, native_argv, resolved_args, validate_judge_qualification


def test_strategy_continuation_restores_the_same_run_with_a_bounded_budget(tmp_path):
    root = Path(__file__).resolve().parents[2] / "experiments/tcs_async_rl"
    old, training = load_configs(root / "rl_strategy_bedrock_v1.json")
    new, recipe = load_configs(root / "rl_strategy_bedrock_v2.json")
    audit = json.loads((root / "evidence/strategy_terminal_20261219.json").read_text())
    assert recipe == training
    assert new["resume"]["source_run"] == old["artifact_archive"]["run_id"] == audit["run"]
    assert new["resume"]["iteration"] == int(audit["terminal"]["checkpoint"]["tracker"]) == 14
    assert initial_optimizer_updates(new) == 15
    assert new["allocation"] == {**old["allocation"], "walltime": "08:16:00"}
    assert new["scope"]["maximum_gpu_hours"] == 8 * 496 / 60
    assert 496 * 60 + 3 * 3600 + 43 * 60 + 58 <= 12 * 3600
    assert new["resource_stop"]["walltime_margin_seconds"] == 7200
    for key in ("dataset_sha256", "dataset_file", "online_group_filter", "judge_config", "judge_qualification"):
        assert old[key] == new[key]
    validate_judge_qualification(new, root)
    for cfg in (old, new):
        assert cfg["scope"]["heldout_reads"] == 0
    run = new["artifact_archive"]["run_id"]
    args, _ = resolved_args(new, training, work_dir=tmp_path, run_dir=tmp_path / run, run_id=run)
    assert args["load"] == new["resume"]["checkpoint_root"]
    assert args["save"] != args["load"]
    assert args["num_rollout"] == old["scope"]["optimizer_updates"] == 10000
    assert new["overrides"] == {
        **old["overrides"],
        "save_trigger_sentinel": old["overrides"]["save_trigger_sentinel"].replace(audit["run"], run),
        "reset_rollout_state": False,
    }
    assert not {"--finetune", "--no-load-optim", "--no-load-rng", "--reset-rollout-state"} & set(native_argv(args))


def test_repair_preserves_optimizer_batch_and_intact_sequences(tmp_path):
    import hashlib
    from miles.utils.seqlen_balancing import first_fit_decreasing_pack

    root = Path(__file__).resolve().parents[2] / "experiments/tcs_async_rl"
    old, training = load_configs(root / "rl_strategy_bedrock_v2.json")
    path = root / "rl_strategy_bedrock_v3.json"
    repair, recipe = load_configs(path)
    replay = json.loads((root / "evidence/strategy_repair_replay_20261219.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == replay["sha256"]
    assert replay["padded_vocab_size"] == replay["vocab_size"] == 248320
    assert recipe == training and repair["resume"] == old["resume"] and initial_optimizer_updates(repair) == 15
    for key in ("dataset_sha256", "dataset_file", "online_group_filter", "judge_config", "judge_qualification"):
        assert old[key] == repair[key]
    validate_judge_qualification(repair, root)
    run = repair["artifact_archive"]["run_id"]
    args, _ = resolved_args(repair, recipe, work_dir=tmp_path, run_dir=tmp_path / run, run_id=run)
    assert args["global_batch_size"] == args["rollout_batch_size"] * args["n_samples_per_prompt"] == 128
    assert args["rollout_max_response_len"] == 90000 and args["seq_length"] == 98304
    assert args["rollout_top_p"] == 1 and args["rollout_top_k"] == -1 and args["sequence_parallel"]
    assert args["load"] == repair["resume"]["checkpoint_root"] and args["load"] != args["save"]
    assert repair["overrides"] == {
        **old["overrides"],
        "save_trigger_sentinel": old["overrides"]["save_trigger_sentinel"].replace(old["artifact_archive"]["run_id"], run),
        "max_tokens_per_gpu": 65536, "log_probs_backend": "fused_lm_head", "lm_head_logits_dtype": "model",
    }
    assert first_fit_decreasing_pack([90406, 37000, 27000], args["max_tokens_per_gpu"]) == [[0], [1, 2]]
    assert replay["progress"]["remaining_whole_minutes_after_finalization"] >= 720
    assert repair["allocation"]["walltime"] == "12:00:00" and repair["resource_stop"]["walltime_margin_seconds"] == 7200
    assert repair["scope"]["heldout_reads"] == 0 and repair["verify_tiled_head"]
    assert len(replay["packing_replay"]) == 16 and all(s["after"]["over_96000"] == 0 for s in replay["packing_replay"])


def test_repair_gpu_sanity_check_must_pass_before_training(tmp_path, monkeypatch):
    import pytest
    from experiments.tcs_async_rl import amd_preflight

    root = Path(__file__).resolve().parents[2] / "experiments/tcs_async_rl"
    path = root / "rl_strategy_bedrock_v3.json"
    repair, training = load_configs(path)
    stages = []

    def failing_check(stage, argv, **kwargs):
        stages.append(stage)
        if stage == "tiled-head-parity":
            assert argv[-1].endswith("[tp2_sp]")
            raise RuntimeError("parity failure")

    monkeypatch.setattr(amd_preflight, "container_prefix", lambda **kw: [])
    monkeypatch.setattr(amd_preflight, "_run", failing_check)
    with pytest.raises(RuntimeError, match="parity failure"):
        amd_preflight._run_gpu_checks(sandbox=None, work_dir=tmp_path, run_dir=tmp_path, config_path=path,
                                      qualification=repair, training=training, env={})
    assert stages == ["training-help", "training-arguments", "tiled-head-parity"]


def test_repair_reads_local_vram(tmp_path):
    from unittest.mock import Mock
    from experiments.tcs_async_rl.amd_preflight import _sample_vram

    device = tmp_path / "card1/device"
    device.mkdir(parents=True)
    (device / "mem_info_vram_used").write_text("2345678\n")
    stop = Mock()
    stop.is_set.side_effect = [False, True]
    _sample_vram(tmp_path, stop, drm=tmp_path)
    stop.wait.assert_called_once_with(2)
    assert json.loads((tmp_path / "trainer-vram.jsonl").read_text())["used_bytes"] == {"card1": 2345678}


def test_final_continuation_uses_actual_source_and_remaining_whole_minutes(tmp_path):
    from experiments.tcs_async_rl.resource_guard import duration_seconds
    from experiments.tcs_async_rl.strategy_progress import remaining_minutes

    root = Path(__file__).resolve().parents[2] / "experiments/tcs_async_rl"
    new, training = load_configs(root / "rl_strategy_bedrock_v4.json")
    old, parent = load_configs(root / new["parent_configuration"]["file"])
    audit = json.loads((root / "evidence/strategy_repair_closure_20261220.json").read_text())
    assert audit["closure_passed"] and audit["progress"]["signal"] == "progress"
    minutes = remaining_minutes(*audit["chronological"]["allocation_seconds"].values())
    assert duration_seconds(new["allocation"]["walltime"]) == minutes * 60 == 598 * 60
    assert new["scope"]["maximum_gpu_hours"] == new["allocation"]["gpus"] * minutes / 60
    assert new["allocation"] == {**old["allocation"], "walltime": "09:58:00"}
    assert new["resource_stop"] == old["resource_stop"] and new["resource_stop"]["walltime_margin_seconds"] == 7200
    assert new["resume"]["source_run"] == old["artifact_archive"]["run_id"] == audit["run"]
    assert new["resume"]["iteration"] == int(audit["checkpoint"]["tracker"]) == audit["last_publication"]["step"]
    assert initial_optimizer_updates(new) == audit["updates_in_lineage"] == 51
    assert new["resume"]["checkpoint_root"] == str(Path(old["overrides"]["save_trigger_sentinel"]).parent / "checkpoints")
    for key in ("dataset_sha256", "dataset_file", "dataset_contract", "online_group_filter", "judge_config",
                "judge_qualification", "verify_tiled_head", "inference_repair"):
        assert new[key] == old[key]
    assert training == parent and new["scope"]["heldout_reads"] == 0
    validate_judge_qualification(new, root)
    run = new["artifact_archive"]["run_id"]
    args, _ = resolved_args(new, training, work_dir=tmp_path, run_dir=tmp_path / run, run_id=run)
    assert args["load"] == new["resume"]["checkpoint_root"] and args["save"] != args["load"]
    assert args["num_rollout"] == new["scope"]["optimizer_updates"] + initial_optimizer_updates(new)
    assert new["overrides"] == {
        **old["overrides"],
        "save_trigger_sentinel": old["overrides"]["save_trigger_sentinel"].replace(audit["run"], run),
        "rm_url": "http://127.0.0.1:18543/score",
    }
    assert not {"--finetune", "--no-load-optim", "--no-load-rng", "--reset-rollout-state"} & set(native_argv(args))


def test_final_space_notification_checks_owner_and_never_submits(tmp_path):
    import subprocess
    from unittest.mock import Mock

    import pytest

    from experiments.tcs_async_rl.strategy_storage_wake import HERE, check_extension

    audit = json.loads((HERE / "evidence/strategy_repair_closure_20261220.json").read_text())
    source = tmp_path / "runs" / audit["run"]
    source.mkdir(parents=True)
    meta = dict(session_uuid=audit["owner"], job_id=audit["job"])
    (source / "submission.json").write_text(json.dumps(meta))
    (source / "thread-notification-config.json").write_text(
        json.dumps(dict(**meta, kind="strategy_resume", thread_id=audit["owner"], completion_enabled=True))
    )
    (source / "conditional-budget.json").write_text(json.dumps(dict(**meta, repair_authorized=True, run=source.name)))
    state = dict(job_id=audit["job"], phase="finished", status="COMPLETED", runtime_acceptance_passed=True,
                 gcs_results=audit["verified_archives"]["results"])
    path = source / "handoff-state.json"
    path.write_text(json.dumps({**state, "phase": "pending"}))
    call = Mock(side_effect=[subprocess.CompletedProcess([], 0, value, "") for value in
                             ["90696450047", "90696450048", "Queued"]])
    with pytest.raises(ValueError, match="source or owner"):
        check_extension(tmp_path, invoke=call)
    call.assert_not_called()
    path.write_text(json.dumps(state))
    assert check_extension(tmp_path, invoke=call) == "waiting for AMD storage"
    check = json.loads((tmp_path / f"strategy-space-{audit['job']}/last-check.json").read_text())
    assert check["vm_required"] == 2816 * 2**20
    assert check_extension(tmp_path, invoke=call) == "storage notification attempted"
    assert check_extension(tmp_path, invoke=call) == "already handled"
    assert [c.args[0][0] for c in call.call_args_list] == ["ssh", "ssh", "codex"]
    assert all("df -B1" in c.args[0][-1] for c in call.call_args_list[:2])
    assert call.call_args.args[0][:4] == ["codex", "queue", "--thread", audit["owner"]]
    assert "598" in call.call_args.args[0][-2]


def test_transport_repair_keeps_the_failed_recipe_and_charges_all_attempts(tmp_path):
    from experiments.tcs_async_rl.resource_guard import duration_seconds
    from experiments.tcs_async_rl.strategy_progress import remaining_minutes

    root = Path(__file__).resolve().parents[2] / "experiments/tcs_async_rl"
    new, training = load_configs(root / "rl_strategy_bedrock_v5.json")
    old, parent = load_configs(root / new["parent_configuration"]["file"])
    audit = json.loads((root / "evidence/strategy_transport_interruption_20261220.json").read_text())
    assert not audit["runtime_passed"] and audit["job"] == "621589"
    elapsed = audit["elapsed_by_job"]
    assert len(elapsed) == 4 and sum(elapsed.values()) == 54620
    minutes = remaining_minutes(*elapsed.values())
    assert duration_seconds(new["allocation"]["walltime"]) == minutes * 60 == 529 * 60
    assert new["allocation"] == {**old["allocation"], "walltime": "08:49:00"}
    assert new["scope"]["maximum_gpu_hours"] == new["allocation"]["gpus"] * minutes / 60
    assert new["resource_stop"]["walltime_margin_seconds"] == 7200
    assert new["resume"]["source_run"] == old["artifact_archive"]["run_id"] == audit["run"]
    assert new["resume"]["iteration"] == int(audit["checkpoint"]["tracker"]) == audit["publications"][-1]["optimizer"]
    assert new["resume"]["checkpoint_root"] == str(Path(old["overrides"]["save_trigger_sentinel"]).parent / "checkpoints")
    assert initial_optimizer_updates(new) == 55 and training == parent
    assert not new["scope"]["heldout_reads"]
    for k in old.keys() - {"status", "job_name", "allocation", "overrides", "scope", "parent_configuration",
                           "artifact_archive", "resume"}:
        assert new[k] == old[k]
    validate_judge_qualification(new, root)
    run = new["artifact_archive"]["run_id"]
    assert new["artifact_archive"] == {**old["artifact_archive"], "run_id": run}
    args, _ = resolved_args(new, training, work_dir=tmp_path, run_dir=tmp_path / run, run_id=run)
    assert args["load"] == new["resume"]["checkpoint_root"] and args["save"] != args["load"]
    assert args["num_rollout"] == new["scope"]["optimizer_updates"] + initial_optimizer_updates(new)
    assert new["overrides"] == {
        **old["overrides"],
        "save_trigger_sentinel": old["overrides"]["save_trigger_sentinel"].replace(audit["run"], run),
        "rm_url": "http://127.0.0.1:18544/score",
    }


def test_bedrock_access_retry_charges_the_empty_attempt_and_restores_the_last_saved_weights(tmp_path):
    from experiments.tcs_async_rl.resource_guard import duration_seconds
    from experiments.tcs_async_rl.strategy_progress import remaining_minutes

    root = Path(__file__).resolve().parents[2] / "experiments/tcs_async_rl"
    audit = json.loads((root / "evidence/strategy_auth_interruption_20261222.json").read_text())
    new, training = load_configs(root / "rl_strategy_bedrock_v6.json")
    old, previous = load_configs(root / new["parent_configuration"]["file"])
    assert audit["job"] == "622045" and audit["run"] == old["artifact_archive"]["run_id"]
    assert audit["pending"]["score"] is None and audit["pending"]["http_status"] == 401
    assert audit["new_updates"] == audit["new_grades"] == 0
    assert audit["new_checkpoint"] == {"tracker": None, "iterations": []}
    assert new["resume"] == old["resume"] and new["resume"]["source_run"] == audit["source"]["source_run"]
    assert new["resume"]["iteration"] == audit["source"]["source_checkpoint"] == 54
    assert initial_optimizer_updates(new) == 55
    elapsed = audit["elapsed_by_job"]
    assert len(elapsed) == 5 and elapsed[audit["job"]] == 464
    minutes = remaining_minutes(*elapsed.values())
    assert duration_seconds(new["allocation"]["walltime"]) == minutes * 60 == 521 * 60
    assert new["allocation"] == {**old["allocation"], "walltime": "08:41:00"}
    assert new["scope"] == {**old["scope"], "purpose": new["scope"]["purpose"], "maximum_gpu_hours": 8 * minutes / 60}
    assert minutes * 60 - new["resource_stop"]["walltime_margin_seconds"] == 401 * 60
    assert training == previous and old.keys() == new.keys()
    for k in old.keys() - {"status", "job_name", "allocation", "overrides", "scope", "parent_configuration",
                           "artifact_archive"}:
        assert new[k] == old[k]
    run = new["artifact_archive"]["run_id"]
    assert run == "strategy-rl-bedrock-v6" and new["artifact_archive"] == {**old["artifact_archive"], "run_id": run}
    assert new["overrides"] == {
        **old["overrides"],
        "save_trigger_sentinel": old["overrides"]["save_trigger_sentinel"].replace(audit["run"], run),
        "rm_url": "http://127.0.0.1:18545/score",
    }
    validate_judge_qualification(new, root)
    args, _ = resolved_args(new, training, work_dir=tmp_path, run_dir=tmp_path / run, run_id=run)
    assert args["load"] == new["resume"]["checkpoint_root"] and args["save"] != args["load"]


def test_transport_space_wake_only_for_verified_failure_and_unsubmitted_repair(tmp_path, monkeypatch):
    import subprocess
    from unittest.mock import Mock

    import pytest

    from experiments.tcs_async_rl import strategy_storage_wake as wake

    closure = "evidence/strategy_transport_closure_20261220.json"
    audit = json.loads((wake.HERE / closure).read_text())
    source = tmp_path / "runs" / audit["run"]
    source.mkdir(parents=True)
    meta = dict(session_uuid=audit["owner"], job_id=audit["job"])
    (source / "submission.json").write_text(json.dumps(meta))
    (source / "thread-notification-config.json").write_text(
        json.dumps(dict(**meta, kind="strategy_resume", thread_id=audit["owner"], completion_enabled=True))
    )
    (source / "conditional-budget.json").write_text(json.dumps(dict(**meta, repair_authorized=True, run=source.name)))
    state = dict(job_id=audit["job"], phase="finished", status="FAILED", runtime_acceptance_passed=False,
                 gcs_results=audit["verified_archives"]["results"])
    path = source / "handoff-state.json"
    path.write_text(json.dumps(state))
    sha256 = wake.file_sha256
    canonical = sha256(path)

    def digest(file):
        if file == path and sha256(file) == canonical:
            return audit["closure_handoff_sha256"]
        return sha256(file)

    monkeypatch.setattr(wake, "file_sha256", digest)
    call = Mock(side_effect=[subprocess.CompletedProcess([], 0, value, "") for value in
                             ["44631089152", "90696450048", "Queued"]])

    def check():
        return wake.check_extension(tmp_path, transport_repair=True, invoke=call)

    path.write_text(json.dumps({**state, "status": "COMPLETED"}))
    with pytest.raises(ValueError, match="source or owner"):
        check()
    path.write_text(json.dumps(state))
    run = source.parent / "strategy-rl-bedrock-v5"
    run.mkdir()
    assert check() == "already handled"
    call.assert_not_called()
    run.rmdir()
    assert check() == "waiting for AMD storage"
    assert check() == "storage notification attempted"
    assert check() == "already handled"
    assert [c.args[0][0] for c in call.call_args_list] == ["ssh", "ssh", "codex"]
    argv = call.call_args.args[0]
    assert argv[:4] == ["codex", "queue", "--thread", audit["owner"]]
    assert all(word in argv[-2] for word in ("621589", "checkpoint 54", "529", "rl_strategy_bedrock_v5.json"))
