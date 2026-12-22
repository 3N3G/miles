"""Prepare and verify the combined W&B history through strategy checkpoint 54."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from experiments.tcs_async_rl import stitch_history as stitch
from experiments.tcs_async_rl.native_metrics import CURATED_METRICS, training_log_config
from experiments.tcs_async_rl.stitch_history import AXIS, PLOTS, read_json, write_json

EVIDENCE = Path(__file__).parent / "evidence"
SOURCES = (
    "strategy_terminal_20261219.json",
    "strategy_repair_terminal_20261220.json",
    "strategy_transport_interruption_20261220.json",
)
MEAN = "return/trailing_10_updates"
TITLE = "Qwen3.5-4B proof strategy training · updates 1–55"
PROJECT = {"entity": "geney", "project": "tcs-async-rl"}


def check_rows(rows, native):
    """Verify every audit field, including diagnostics logged on selected steps only."""
    for step, (row, expected) in enumerate(zip(rows, native, strict=True)):
        if row[AXIS] != step + 1 or expected["optimizer_step"] != step:
            raise ValueError(f"Incorrect update coordinate at {step}")
        audit = {k.removeprefix("audit/"): v for k, v in row.items() if k.startswith("audit/")}
        if audit != expected:
            raise ValueError(f"Incomplete or conflicting audit at {step}")
        for metric, (source, *_) in PLOTS.items():
            if row[metric] != row[source]:
                raise ValueError(f"Incorrect chart value for {metric} at {step}")
    return sum(map(len, native))


def prepare(directory, runs):
    from experiments.tcs_async_rl.strategy_training_plots import reward_series

    if (directory / "wandb-pending.json").exists():
        raise ValueError("Publication already started")
    rows = read_json(directory / "history.json")
    segments = read_json(directory / "lineage.json")
    closure = read_json(EVIDENCE / "strategy_transport_closure_20261220.json")
    saved = int(closure["checkpoint"]["tracker"])
    lineage = stitch.lineage(runs, closure["run"], saved)
    if not closure["closure_passed"] or len(rows) != saved + 1 or any(
        not source.items() <= segment.items() for source, segment in zip(lineage, segments, strict=True)
    ):
        raise ValueError("Incorrect saved lineage")
    verified = read_json(directory / "native-verification.json")
    for name, digest in verified["files"].items():
        original = closure["weights"]["files"][f"rollout/{saved}/debug_events/{name}"]
        if digest != original["sha256"]:
            raise ValueError("The native events differ from the archived checkpoint")
    native, setups = [], []
    for segment, source in zip(segments, SOURCES, strict=True):
        data = read_json(EVIDENCE / source)
        folder = runs / data["run"]
        if segment["source_run"] != data["run"]:
            raise ValueError("Segment source differs")
        native.extend(data["native"])
        setups.append(training_log_config(folder, read_json(folder / "resolved-config.json")))
    count = check_rows(rows, native)
    for row, (step, value, mean) in zip(rows, reward_series(), strict=True):
        if row["return/train"] != value or row["audit/optimizer_step"] != step:
            raise ValueError("Score differs from the verified batch")
        if mean is not None:
            row[MEAN] = mean
        for key, source in CURATED_METRICS.items():
            if "audit/" + source in row:
                row[key] = row["audit/" + source]

    # Keep differing runtime settings attached to the segment that actually used them.
    shared = ("model", "data", "judge", "judge_system_prompt", "judge_prompt_sha256", "question_count",
              "dataset_sha256", "gradient_accumulation", "advantage_definition")
    setup = {k: setups[0][k] for k in shared}
    if any(s[k] != setup[k] for s in setups for k in shared):
        raise ValueError("Source model, data or grading protocol changed")
    args = [s["training"] for s in setups]
    common = {k: v for k, v in args[0].items() if all(k in a and a[k] == v for a in args)}
    setup["training"] = common
    setup["training_by_source"] = {
        s["source_run"]: {k: v for k, v in a.items() if k not in common}
        for s, a in zip(segments, args, strict=True)
    }
    context = {
        "setup": setup,
        "limitation": "Training batches contain selected groups. Question mix varies. This run has no test scores.",
        "notes": (
            "Qwen3.5-4B on medium and hard proof strategy. Saved updates 1–55 correspond to optimizer IDs 0–54. "
            "Each update used 16 groups of eight answers. Return shows the mean raw rubric score out of seven "
            "and its trailing ten-update mean. The latter starts at update 10. "
            "The filter excluded eight zeroes or at least seven scores of five or higher. "
            "The prefilter series measures newly graded groups and has no observation at update 52. "
            "Two attempts made no updates and contribute no rows. Original runs retain their terminal states."
        ),
    }
    write_json(directory / "context.json", context)
    write_json(directory / "history.json", rows)
    write_json(directory / "audit-counts.json", {
        "values": count, "points": Counter(k for r in rows for k in r if k.startswith("audit/")),
        "source_checkpoint": closure["weights"]["receipt"],
    })
    stitch.render(directory, caption="Training batches contain selected groups. The mix of questions varies by update.")


def sections():
    from wandb_workspaces import workspaces as ws
    from wandb_workspaces.reports import v2 as panels

    def plot(title, unit, *keys):
        return panels.LinePlot(title=title, x=AXIS, y=list(keys), title_x="Saved optimizer update",
                               title_y=unit, smoothing_type="none", smoothing_factor=0)

    def original(key, *extra):
        _, title, unit, _ = PLOTS[key]
        return plot(title, unit, key, *extra)

    def section(name, charts, *, expanded=True):
        return ws.Section(
            name=name, panels=charts, is_open=expanded, pinned=name == "Return",
            layout_settings=ws.SectionLayoutSettings(columns=1 if name == "Return" else 2),
            panel_settings=ws.SectionPanelSettings(x_axis=AXIS),
        )

    return [
        section("Return", [original("return/train", MEAN)]),
        section("Policy health", [
            original("policy/entropy"), original("policy/reference_kl"),
            plot("Gradient norm", "Norm", "audit/train/grad_norm"),
            plot("Trainer–rollout mismatch", "Sampled k3 estimate", "audit/train/train_rollout_kl"),
        ]),
        section("Generation", [original("generation/response_tokens"), original("generation/cap_fraction")]),
        section("Question mix and filtering", [
            plot("Consumed reward by difficulty", "Points out of 7",
                 "audit/rollout/by_difficulty/hard/raw_reward", "audit/rollout/by_difficulty/medium/raw_reward"),
            plot("New groups before filtering", "Points out of 7", "audit/rollout/raw_reward_unfiltered"),
            plot("Within-group variance", "Variance of score divided by 7",
                 "audit/rollout/cap_penalty/quality_within_group_variance"),
            plot("Constant scores in retained groups", "Fraction", "audit/rollout/constant_reward_group_fraction"),
        ], expanded=False),
        section("Optimization", [
            plot("Effective sample size", "Ratio", "audit/train/ess_ratio"),
            plot("Policy clipping", "Fraction", "audit/train/pg_clipfrac"),
            plot("Gradient accumulation", "Microbatches", "audit/train/num_microbatches"),
            plot("Learning rate", "Learning rate", "audit/train/lr-pg_0"),
        ], expanded=False),
        section("Async performance", [
            plot("Maximum policy lag", "Updates", "audit/rollout/fully_async/max_staleness"),
            plot("Update duration", "Seconds", "audit/perf/step_time"),
        ], expanded=False),
    ]


def verify_panels(spec, rows, run_id, required):
    section = spec["section"]
    if [s["search"]["query"] for s in section["runSets"]] != [run_id]:
        raise ValueError("Workspace does not select the exact reconstruction")
    counts = {}
    for group in section["panelBankConfig"]["sections"]:
        for panel in group["panels"]:
            config = panel["config"]
            if config["xAxis"] != AXIS:
                raise ValueError("Panel axis differs")
            for key in config["metrics"]:
                values = [row[key] for row in rows if row.get(key) is not None]
                if not values or not all(map(math.isfinite, values)):
                    raise ValueError(f"Invalid panel data for {key}")
                counts[key] = len(values)
    if any(counts.get(key) != len(rows) for key in required):
        raise ValueError("At least one original panel is incomplete")
    return counts


def workspace(directory):
    import wandb
    from wandb_workspaces import workspaces as ws
    from wandb_workspaces._graphql import execute_graphql
    from experiments.tcs_async_rl.wandb_dashboard import VIEW_QUERY

    api = wandb.Api()
    receipt = read_json(directory / "wandb-receipt.json")
    remote = api.run(receipt["run_path"])
    expected = read_json(directory / "history.json")
    history = list(remote.scan_history(use_cache=False))
    if remote.state != "finished" or stitch.checked_prefix(history, expected) != len(expected) or len(history) != len(expected):
        raise ValueError("Wait for all history rows before creating a workspace")

    def views():
        result = execute_graphql(api, VIEW_QUERY, PROJECT)
        return {e["node"]["id"]: e["node"] for e in result["project"]["allViews"]["edges"]}

    before = views()
    prior = read_json(EVIDENCE / "tcs_full_history_20261202.json")["workspace"]
    required = prior["validated_points_by_metric"]
    original = json.loads(before[prior["view_id"]]["spec"])["section"]["panelBankConfig"]["sections"]
    if {m for s in original for p in s["panels"] for m in p["config"]["metrics"]} != set(required):
        raise ValueError("Check the previous workspace for newly added metrics")
    matches = [v for v in before.values() if v["displayName"] == TITLE]
    if not matches:
        ws.Workspace(**PROJECT, name=TITLE, sections=sections(), auto_generate_panels=False,
                     runset_settings=ws.RunsetSettings(query=remote.id)).save_as_new_view()
    after = views()
    if any(after.get(k) != v for k, v in before.items()):
        raise ValueError("An existing view changed during publication")
    view, = [v for v in after.values() if v["displayName"] == TITLE]
    spec = json.loads(view["spec"])
    counts = verify_panels(spec, history, remote.id, required)
    key = view["name"].removeprefix("nw-").removesuffix("-v")
    url = remote.url.rsplit("/runs/", 1)[0] + "?nw=" + key
    write_json(directory / "workspace-spec.json", spec)
    write_json(directory / "workspace-verification.json", {
        "url": url, "view_id": view["id"], "view_name": view["name"], "axis": AXIS,
        "original_workspaces_unchanged": len(before), "validated_points_by_metric": counts,
        "prior_chart_metrics": sorted(required), "run_state": remote.state, "rows": len(history),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "publish", "workspace"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.action == "prepare":
        prepare(directory, directory.parent)
    elif args.action == "publish":
        stitch.publish(directory, directory.name, context=read_json(directory / "context.json"))
    else:
        workspace(directory)
