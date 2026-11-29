"""Compare completed control runs using native evaluation times, without new training.

The allocation clock includes startup, training, evaluation and checkpointing.
Queueing and previous failed allocations are excluded from the primary view.
Stored 250-update results are never changed or extrapolated.
"""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def allocation_clock(scheduler, cluster_timezone):
    if scheduler["state"] != "COMPLETED" or scheduler["exit_code"] != "0:0":
        raise ValueError("Time comparison requires successfully completed allocations")
    zone = ZoneInfo(cluster_timezone)
    raw = [datetime.datetime.fromisoformat(scheduler[key])
           for key in ("start_cluster_time", "end_cluster_time")]
    if any(value.tzinfo is not None for value in raw):
        raise ValueError("Expected naive scheduler times with an explicit cluster timezone")
    start, end = [value.replace(tzinfo=zone).astimezone(datetime.UTC) for value in raw]
    hours, minutes, seconds = map(int, scheduler["elapsed"].split(":"))
    elapsed = hours * 3600 + minutes * 60 + seconds
    if elapsed <= 0 or (end - start).total_seconds() != elapsed:
        raise ValueError("Scheduler elapsed time and allocation timestamps disagree")
    return start, end, elapsed


def join_evaluation_times(summaries, events, start, end, gpus):
    by_version = {}
    for event in events:
        metrics = event.get("metrics", {})
        if "eval/gsm8k" not in metrics:
            continue
        version = metrics["eval/gsm8k/weight_version/min"]
        if version != int(version) or version in by_version:
            raise ValueError("Evaluation weight versions are nonintegral or duplicated")
        if (
            metrics["eval/gsm8k/weight_version/max"] != version
            or metrics["eval/gsm8k/weight_version/mean"] != version
            or metrics["eval/gsm8k/weight_version/mixed_version_ratio"] != 0
            or metrics["eval/step"] != (version - 1 if version else 0)
        ):
            raise ValueError("Evaluation optimizer coordinate or weight version disagrees")
        by_version[version] = event
    if set(by_version) != {item["optimizer_updates"] for item in summaries}:
        raise ValueError("Portable evaluations and native timed evaluations differ")
    baseline = next(item for item in summaries if item["optimizer_updates"] == 0)
    points = []
    for item in sorted(summaries, key=lambda value: value["optimizer_updates"]):
        event = by_version[item["optimizer_updates"]]
        metrics = event["metrics"]
        timestamp = datetime.datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
        if timestamp.tzinfo is None or not start <= timestamp <= end:
            raise ValueError("Evaluation timestamp falls outside its allocated GPU time")
        if (
            metrics["eval/gsm8k"] != item["accuracy"]
            or metrics["eval/gsm8k/num_training_samples"] != item["answers"]
            or item["correct"] != sum(item["scores"].values())
            or item["accuracy"] != item["correct"] / item["answers"]
            or item["scores"].keys() != baseline["scores"].keys()
            or item["answers"] != len(item["scores"])
        ):
            raise ValueError("Timed native evaluation differs from its portable score record")
        elapsed = (timestamp - start).total_seconds()
        points.append({**item, "evaluation_completed_utc": timestamp.isoformat(),
                       "elapsed_seconds": elapsed, "gpu_hours": elapsed * gpus / 3600,
                       "change_from_baseline": item["accuracy"] - baseline["accuracy"]})
    if not points or points[0]["optimizer_updates"] != 0:
        raise ValueError("Missing timed baseline")
    if any(b["elapsed_seconds"] <= a["elapsed_seconds"] for a, b in zip(points, points[1:], strict=False)):
        raise ValueError("Evaluation times do not increase with optimizer updates")
    return points


def select_time_points(reference, cispo, budget_seconds):
    latest = {}
    for name, points in (("reference", reference), ("cispo", cispo)):
        eligible = [point for point in points if point["elapsed_seconds"] <= budget_seconds]
        if not eligible:
            raise ValueError("Common budget ends before a baseline evaluation")
        latest[name] = max(eligible, key=lambda point: point["elapsed_seconds"])
    anchor = latest["cispo"]
    nearby = min(reference, key=lambda point: (abs(point["elapsed_seconds"] - anchor["elapsed_seconds"]),
                                             point["elapsed_seconds"]))
    return {
        "latest_evaluations_within_common_budget": latest,
        "nearest_reference_evaluation_to_cispo_endpoint": nearby,
        "nearby_time_gap_seconds": nearby["elapsed_seconds"] - anchor["elapsed_seconds"],
        "nearby_reference_over_common_budget_seconds": max(0, nearby["elapsed_seconds"] - budget_seconds),
    }


def load_run(directory, cluster_timezone):
    config = json.loads((directory / "approved-config.json").read_text())
    monitor = json.loads((directory / "monitor-complete.json").read_text())
    start, end, elapsed = allocation_clock(monitor["scheduler"], cluster_timezone)
    inputs = [directory / name for name in ("approved-config.json", "monitor-complete.json", "control-complete.json",
                                            "events/rollout_executor.jsonl", "final-publication.json")]
    summaries = []
    for path in (directory / "evaluations").glob("*.json"):
        item = json.loads(path.read_text())
        response = directory / item["responses"]
        if _sha256(response) != item["sha256"]:
            raise ValueError("An evaluation response archive changed")
        summaries.append({**item, "summary_file": str(path.relative_to(directory))})
        inputs.extend((path, response))
    events = [json.loads(line) for line in (directory / "events/rollout_executor.jsonl").open()]
    gpus = config["allocation"]["physical_gpus"]
    points = join_evaluation_times(summaries, events, start, end, gpus)
    complete = json.loads((directory / "control-complete.json").read_text())
    if complete["uninformative"] or points[-1]["optimizer_updates"] != complete["optimizer_updates"]:
        raise ValueError("Timed curve does not reach the completed optimizer endpoint")
    expected = list(range(0, complete["optimizer_updates"] + 1, config["shared"]["eval_interval"]))
    if expected[-1] != complete["optimizer_updates"]:
        expected.append(complete["optimizer_updates"])
    if [point["optimizer_updates"] for point in points] != expected:
        raise ValueError("Timed curve is missing a predeclared evaluation")
    publication = json.loads((directory / "final-publication.json").read_text())
    if not publication["verified"]:
        raise ValueError("Source run has no verified immutable publication")
    return {"run": directory.name, "arm": config["arm"], "gpus": gpus,
            "matching_setup": {key: config[key] for key in ("model", "data", "partitions")},
            "allocation_start_utc": start.isoformat(), "allocation_end_utc": end.isoformat(),
            "successful_allocation_seconds": elapsed, "evaluations": points,
            "source_publication": publication, "input_sha256": {
                str(path.relative_to(directory)): _sha256(path) for path in inputs}}


def compare(reference_directory, cispo_directory, cluster_timezone):
    # Reuse the predeclared question-bootstrap calculation. No hypothesis-test
    # claims are added by this posthoc descriptive comparison.
    from experiments.tcs_async_rl.gsm8k_results import paired_accuracy

    reference = load_run(reference_directory, cluster_timezone)
    cispo = load_run(cispo_directory, cluster_timezone)
    if (reference["arm"] != "reference" or cispo["arm"] != "cispo"
            or reference["gpus"] != cispo["gpus"]
            or reference["matching_setup"] != cispo["matching_setup"]
            or reference["evaluations"][0]["scores"].keys() != cispo["evaluations"][0]["scores"].keys()):
        raise ValueError("Time comparison requires matching GPU count, model, data and validation membership")
    budget = min(reference["successful_allocation_seconds"], cispo["successful_allocation_seconds"])
    if cispo["successful_allocation_seconds"] > reference["successful_allocation_seconds"]:
        raise ValueError("This comparison expects the CISPO allocation to finish first")
    selected = select_time_points(reference["evaluations"], cispo["evaluations"], budget)
    before = selected["nearest_reference_evaluation_to_cispo_endpoint"]
    after = selected["latest_evaluations_within_common_budget"]["cispo"]
    paired = paired_accuracy(before["scores"], after["scores"])
    return {
        "posthoc": True, "new_gpu_jobs": 0, "original_primary_results_changed": False,
        "analysis_code_sha256": _sha256(Path(__file__)),
        "time_basis": "Elapsed successful Slurm allocation time, including startup, evaluation and saving; queueing and previous failures excluded.",
        "cluster_timezone_for_naive_scheduler_times": cluster_timezone,
        "common_budget_seconds": budget, "common_budget_gpu_hours": budget * reference["gpus"] / 3600,
        "reference": reference, "cispo": cispo, "selected": selected,
        "nearby_paired_accuracy_difference": {
            key: paired[key] for key in ("questions", "change", "wrong_to_right", "right_to_wrong",
                                         "paired_problem_bootstrap_95_interval", "bootstrap_seed", "bootstrap_samples")},
        "limitations": [
            "Latest completed evaluations within a budget can be old measurements, not accuracy measured at that exact time.",
            "The nearest-time comparison can include a reference evaluation after the common allocation budget; its gap is explicit.",
            "Lines join measured points only. No unmeasured accuracy is interpolated, extrapolated or selected by reward.",
            "The paired interval is descriptive and posthoc, without training-seed uncertainty or correction for exploratory comparisons.",
            "No asynchronous training was observed beyond its 250-update allocation. An equal51-minute training comparison is unavailable.",
            "Batching, filtering, sampling and policy loss also differ, so equal time does not isolate asynchronous scheduling.",
        ],
    }


def plot(result, output):
    # Plotting dependencies stay optional for CPU timestamp-validation tests.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.tcs_async_rl.gsm8k_plots import ARM_COLORS

    captions = {}
    gpu_count = result["reference"]["gpus"]
    budget = result["common_budget_seconds"] / 60
    nearby = result["selected"]["nearest_reference_evaluation_to_cispo_endpoint"]["elapsed_seconds"] / 60
    for metric, ylabel, bounds in (("accuracy", "Exact validation accuracy (%)", (0, 100)),
                                   ("change_from_baseline", "Change from own baseline (percentage points)", (-15, 15))):
        for window in ("full", "common"):
            fig, axis = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
            for arm, label in (("reference", "Reference"), ("cispo", "Async CISPO")):
                points = result[arm]["evaluations"]
                axis.plot([p["elapsed_seconds"] / 60 for p in points], [100 * p[metric] for p in points],
                          color=ARM_COLORS[arm], marker="o", markersize=4, linewidth=1.5, label=label)
            axis.axvline(budget, color="0.35", linestyle="--", linewidth=1, label="CISPO allocation ended")
            if metric == "change_from_baseline":
                axis.axhline(0, color="0.6", linewidth=.8)
            maximum = (max(budget, nearby) + .6 if window == "common"
                       else max(result[a]["successful_allocation_seconds"] for a in ("reference", "cispo")) / 60 + 1)
            axis.set(xlim=(0, maximum), ylim=bounds, xlabel="Elapsed allocated time (minutes)", ylabel=ylabel)
            questions = len(result["reference"]["evaluations"][0]["scores"])
            axis.set_title(f"Measured validation performance versus GPU time\n{gpu_count} GPUs per run; one seed; {questions} validation questions")
            secondary = axis.secondary_xaxis("top", functions=(lambda minutes: minutes * gpu_count / 60,
                                                               lambda hours: hours * 60 / gpu_count))
            secondary.set_xlabel("Allocated GPU-hours")
            axis.grid(alpha=.2)
            axis.legend(loc="lower right", fontsize=9)
            name = f"{metric}-versus-time-{window}.png"
            fig.savefig(output / name, dpi=160)
            plt.close(fig)
            captions[name] = ("Each circle is a completed native evaluation at its measured allocation time. "
                              "Lines join measurements without imputing accuracy between them. The asynchronous run ended early. "
                              "No seed error bars. The nearby-checkpoint descriptive question interval is in comparison.json.")
    (output / "captions.json").write_text(json.dumps(captions, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-directory", type=Path, required=True)
    parser.add_argument("--cispo-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cluster-timezone", default="America/Chicago")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a fresh output directory to preserve prior analyses")
    result = compare(args.reference_directory, args.cispo_directory, args.cluster_timezone)
    args.output.mkdir(parents=True)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result, args.output)
    print(json.dumps({key: result[key] for key in ("common_budget_seconds", "common_budget_gpu_hours",
                                                  "nearby_paired_accuracy_difference")}, indent=2))


if __name__ == "__main__":
    main()
