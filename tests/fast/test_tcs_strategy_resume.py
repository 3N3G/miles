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
