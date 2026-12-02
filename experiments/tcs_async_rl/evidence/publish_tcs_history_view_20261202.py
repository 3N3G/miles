"""Create a dedicated stitched-history view, preserving all existing workspaces."""

import json
import math
from pathlib import Path
from urllib.parse import urlparse

import wandb
from wandb_workspaces import workspaces as ws
from wandb_workspaces._graphql import execute_graphql
from wandb_workspaces.reports import v2 as panels

from experiments.tcs_async_rl.stitch_history import AXIS, PLOTS, checked_prefix
from experiments.tcs_async_rl.wandb_dashboard import VIEW_QUERY


def main():
    directory = Path("/home/ubuntu/.cache/miles/tcs-async-rl/runs/tcs-full-history-20261202")
    receipt = directory / "workspace-verification.json"
    if receipt.exists():
        print(receipt.read_text())
        return
    api = wandb.Api()
    variables = {"entity": "geney", "project": "tcs-async-rl"}

    def views():
        value = execute_graphql(api, VIEW_QUERY, variables)
        return {row["node"]["id"]: row["node"] for row in value["project"]["allViews"]["edges"]}

    before = views()
    expected = json.loads((directory / "history.json").read_text())
    remote = api.run("geney/tcs-async-rl/tcs-full-history-20261202")
    assert remote.state == "finished" and checked_prefix(list(remote.scan_history(use_cache=False)), expected) == len(expected)
    groups = {"Return": [], "Policy health": [], "Generation": []}
    for metric, (_, title, unit, limits) in PLOTS.items():
        group = {"return": "Return", "policy": "Policy health", "generation": "Generation"}[metric.split("/")[0]]
        groups[group].append(panels.LinePlot(title=title, x=AXIS, y=[metric], title_x="Saved optimizer update (one-based)",
                                            title_y=unit, range_y=limits or (None, None), smoothing_type="none", smoothing_factor=0))
    for metric, title in [("audit/train/grad_norm", "Gradient norm"), ("audit/train/train_rollout_kl", "Trainer–rollout mismatch")]:
        groups["Policy health"].append(panels.LinePlot(title=title, x=AXIS, y=[metric], smoothing_type="none", smoothing_factor=0))
    workspace = ws.Workspace(
        **variables, name="TCS complete saved history: updates1–137",
        sections=[ws.Section(name=name, panels=charts, is_open=True, pinned=name == "Return",
                             layout_settings=ws.SectionLayoutSettings(columns=1 if name == "Return" else 2),
                             panel_settings=ws.SectionPanelSettings(x_axis=AXIS)) for name, charts in groups.items()],
        runset_settings=ws.RunsetSettings(query="tcs-full-history-20261202"), auto_generate_panels=False,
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
                points = [row for row in expected if metric in row]
                assert points and all(math.isfinite(row[metric]) for row in points)
                counts[metric] = len(points)
    latest = api.run("geney/tcs-async-rl/tcs-full-history-20261202")
    assert latest.state == "finished" and checked_prefix(list(latest.scan_history(use_cache=False)), expected) == len(expected)
    # This SDK drops the app URL's path prefix. Derive the frontend project URL
    # from the actual run URL, preserving the SDK-generated workspace query.
    url = remote.url.rsplit("/runs/", 1)[0] + "?" + urlparse(workspace.url).query
    value = {"url": url, "view_id": view["id"], "view_name": view["name"], "axis": AXIS,
             "validated_points_by_metric": counts, "original_workspaces_unchanged": len(before),
             "run_history_points_unchanged": len(expected), "run_state": latest.state}
    receipt.write_text(json.dumps(value, indent=2) + "\n")
    (directory / "workspace-spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(value))


if __name__ == "__main__":
    main()
