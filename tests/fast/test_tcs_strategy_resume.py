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
