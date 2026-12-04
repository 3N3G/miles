"""Create and verify a dedicated live group-eight view without writing history."""

import datetime
import json
import math
from pathlib import Path
from urllib.parse import urlparse

import wandb
from wandb_workspaces import workspaces as ws
from wandb_workspaces._graphql import execute_graphql

from experiments.tcs_async_rl.wandb_dashboard import AXIS, VIEW_QUERY, line


def main():
    directory = Path("/home/ubuntu/.cache/miles/tcs-async-rl/runs/easy-medium-group8-v3")
    receipt = directory / "workspace-verification.json"
    if receipt.exists():
        print(receipt.read_text())
        return
    api = wandb.Api()
    variables = {"entity": "geney", "project": "tcs-async-rl"}
    path = "geney/tcs-async-rl/261204-035009-331-native"

    def views():
        value = execute_graphql(api, VIEW_QUERY, variables)
        return {row["node"]["id"]: row["node"] for row in value["project"]["allViews"]["edges"]}

    before = views()
    remote = api.run(path)
    history = list(remote.scan_history(use_cache=False))
    assert remote.state == "running" and history
    groups = {
        "Return": [
            line("Mean raw rubric reward", ["audit/rollout/episode_raw_reward"], "Points (0–7)", (0, 7)),
            line("Raw reward by difficulty", [f"audit/rollout/by_difficulty/{d}/raw_reward" for d in ("easy", "medium")], "Points (0–7)", (0, 7)),
        ],
        "Policy health": [
            line("Full policy entropy", ["audit/train/full_policy_entropy"], "Nats per token"),
            line("Divergence from initialization", ["audit/train/kl_loss"], "Sampled k3 estimate"),
            line("Trainer–rollout divergence", ["audit/train/train_rollout_kl"], "Sampled k3 estimate"),
            line("Gradient norm", ["audit/train/grad_norm"], "Norm"),
            line("Importance weight effective sample size", ["audit/train/ess_ratio"], "Fraction", (0, 1)),
            line("Update direction on consumed batch", ["audit/train/update_direction/surrogate_gain"], "Surrogate gain"),
        ],
        "Generation": [
            line("Mean response length", ["audit/rollout/response_lengths"], "Tokens"),
            line("Answers reaching the token cap", ["audit/rollout/truncated_ratio"], "Fraction", (0, 1)),
            line("Consumed token weight staleness", ["audit/rollout/fully_async/token_weighted_staleness"], "Optimizer updates"),
        ],
        "Training coverage": [
            line("Fraction of question variants consumed", ["audit/rollout/corpus_coverage_fraction"], "Fraction", (0, 1)),
            line("Groups with constant quality reward", ["audit/rollout/constant_reward_group_fraction"], "Fraction", (0, 1)),
            line("Within-group reward variance", ["audit/rollout/cap_penalty/quality_within_group_variance"], "Population variance of score/7", (0, 0.25)),
            line("Actual gradient accumulation", ["audit/train/num_microbatches"], "Microbatches per optimizer update"),
        ],
    }
    workspace = ws.Workspace(
        **variables, name="TCS original Qwen4B: eight answers, batch256",
        sections=[ws.Section(name=name, panels=charts, is_open=True, pinned=name == "Return",
                             layout_settings=ws.SectionLayoutSettings(columns=1 if name == "Return" else 2),
                             panel_settings=ws.SectionPanelSettings(x_axis=AXIS)) for name, charts in groups.items()],
        runset_settings=ws.RunsetSettings(query="261204-035009-331-native"), auto_generate_panels=False,
    ).save_as_new_view()
    after = views()
    assert all(after[key] == value for key, value in before.items())
    created = set(after) - set(before)
    assert len(created) == 1
    view = after[created.pop()]
    spec = json.loads(view["spec"])
    counts = {}
    for section in spec["section"]["panelBankConfig"]["sections"]:
        for panel in section.get("panels", []):
            config = panel["config"]
            assert config["xAxis"] == AXIS
            for metric in config["metrics"]:
                points = [row for row in history if metric in row and AXIS in row]
                assert points and all(math.isfinite(row[metric]) for row in points)
                counts[metric] = len(points)
    latest = api.run(path)
    rows = list(latest.scan_history(use_cache=False))
    # The live single writer can append while the view is saved. Verify its
    # original points persist without requiring the active history to freeze.
    for old in history:
        matches = [row for row in rows if row.get(AXIS) == old.get(AXIS)]
        assert matches and all(all(row.get(key) == value for key, value in old.items()) for row in matches)
    url = remote.url.rsplit("/runs/", 1)[0] + "?" + urlparse(workspace.url).query
    result = {"verified_at_utc": datetime.datetime.now(datetime.UTC).isoformat(), "url": url,
              "view_id": view["id"], "view_name": view["name"], "axis": AXIS,
              "validated_points_by_metric": counts, "original_workspaces_unchanged": len(before),
              "original_history_points_preserved": len(history), "latest_history_points": len(rows),
              "run_state": latest.state, "history_writer_started": False}
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    (directory / "workspace-spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
