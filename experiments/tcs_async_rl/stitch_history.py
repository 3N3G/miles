"""Reconstruct saved TCS training history without changing its source runs.

The checkpoint resume chain owns segment boundaries. Existing single-writer
W&B audits supply rows, independently checked against frozen native events.
Display updates are one-based. Native optimizer IDs remain unchanged.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path


AXIS = "history/update"
REQUIRED = {"audit/train/pg_loss", "audit/rollout/episode_raw_reward"}
PLOTS = {
    "return/train": ("audit/rollout/episode_raw_reward", "Consumed training reward", "Rubric points (0–7)", (0, 7)),
    "policy/entropy": ("audit/train/full_policy_entropy", "Full-policy entropy", "Nats per token", None),
    "policy/reference_kl": ("audit/train/kl_loss", "Divergence from the reference", "Sampled k3 estimate", None),
    "generation/response_tokens": ("audit/rollout/response_lengths", "Mean response length", "Tokens", (0, 90000)),
    "generation/cap_fraction": ("audit/rollout/truncated_ratio", "Answers reaching the token cap", "Fraction", (0, 1)),
}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lineage(runs, leaf, iteration):
    """Walk actual resume metadata, cutting each parent at its loaded checkpoint."""
    segments, visited = [], set()
    while True:
        if leaf in visited:
            raise ValueError("Checkpoint lineage contains a cycle")
        visited.add(leaf)
        path = runs / leaf / "approved-config.json"
        config = read_json(path)
        resume = config.get("resume")
        first = resume["iteration"] + 1 if resume else 0
        if iteration < first:
            raise ValueError("Saved endpoint precedes the segment's first new update")
        segments.append({"source_run": leaf, "first_step": first, "last_saved_step": iteration,
                         "approved_config_sha256": sha256(path)})
        if not resume:
            break
        leaf, iteration = resume["source_run"], resume["iteration"]
    return list(reversed(segments))


def audit_rows(history):
    """Use only the separately verified audit coordinates, never merged _step."""
    result = {}
    for row in history:
        if "audit/optimizer_step" not in row:
            continue
        step = row["audit/optimizer_step"]
        if type(step) is not int or step < 0:
            raise ValueError("Invalid native optimizer coordinate")
        values = {key: value for key, value in row.items()
                  if key.startswith("audit/") and type(value) in (int, float)}
        if not REQUIRED <= values.keys() or not all(math.isfinite(v) for v in values.values()):
            raise ValueError("Incomplete or nonfinite source audit row")
        if step in result:
            raise ValueError("Duplicated optimizer coordinate in source audit")
        result[step] = values
    return result


def assemble(segments, exports):
    rows, discarded = [], []
    for index, segment in enumerate(segments):
        source = segment["source_run"]
        observed = audit_rows(exports[source]["history"])
        expected = range(segment["first_step"], segment["last_saved_step"] + 1)
        if not set(expected) <= observed.keys():
            raise ValueError("Source audit has a gap inside the saved lineage")
        for step in expected:
            if step != len(rows):
                raise ValueError("Saved lineage is not contiguous from zero")
            point = {**observed[step], AXIS: step + 1, "history/segment": index,
                     "source/run": source, "source/url": exports[source]["url"]}
            point.update({target: point[native] for target, (native, *_) in PLOTS.items() if native in point})
            rows.append(point)
        discarded.extend({"source_run": source, "optimizer_step": step, "metrics": observed[step]}
                         for step in sorted(observed) if step > segment["last_saved_step"])
    return rows, discarded


def verify_native(rows, events):
    """Independently check every logged scalar in the frozen actor/rollout files."""
    planned = {row["audit/optimizer_step"]: row for row in rows}
    checked, seen = 0, {}
    for name in ("actor_cell00000_rank00000.jsonl", "rollout_executor.jsonl"):
        path = events / name
        for line in path.read_text().splitlines():
            event = json.loads(line)
            step = event.get("rollout_id")
            if event.get("type") != "metric" or step not in planned:
                continue
            for key, value in event["metrics"].items():
                if type(value) not in (int, float):
                    continue
                coordinate = (step, key)
                if coordinate in seen and seen[coordinate] != value:
                    raise ValueError("Conflicting frozen native scalar")
                seen[coordinate] = value
                if planned[step].get("audit/" + key) != value:
                    raise ValueError(f"Native scalar mismatch at {coordinate}")
                checked += 1
    for step in planned:
        if any((step, key.removeprefix("audit/")) not in seen for key in REQUIRED):
            raise ValueError("A stitched update lacks native optimizer or reward evidence")
    return {"native_scalars_checked": checked, "rows_checked": len(planned),
            "files": {name: sha256(events / name) for name in
                      ("actor_cell00000_rank00000.jsonl", "rollout_executor.jsonl")}}


def collect(directory, runs, leaf, iteration, overrides, events):
    # Only this explicit network command imports the optional authenticated SDK.
    import wandb

    segments = lineage(runs, leaf, iteration)
    api, exports = wandb.Api(), {}
    for segment in segments:
        source = segment["source_run"]
        override = overrides.get(source)
        metrics_run = override["metrics_run"] if override else source
        metadata = read_json(runs / metrics_run / "wandb-live-metrics.json")
        url = metadata["url"]
        path = "geney/tcs-async-rl/" + url.rsplit("/", 1)[-1]
        remote = api.run(path)
        if remote.state not in ("failed", "finished"):
            raise ValueError("Source W&B run must be terminal")
        history = list(audit_rows(remote.scan_history(use_cache=False)).values())
        exports[source] = {"url": url, "state": remote.state, "history": history,
                           "metrics_run": metrics_run, "override": override}
        config = read_json(runs / source / "approved-config.json")
        validated = read_json(runs / source / "validated-native-arguments.json")["validated"]
        segment["judge_config"] = config["judge_config"]
        segment["training"] = {key: validated[key] for key in
                               ("global_batch_size", "rollout_batch_size", "n_samples_per_prompt", "lr",
                                "rollout_temperature", "rollout_top_p", "rollout_top_k", "rollout_max_response_len")}
    rows, discarded = assemble(segments, exports)
    verified = verify_native(rows, events)
    write_json(directory / "source-exports.json", exports)
    write_json(directory / "lineage.json", segments)
    write_json(directory / "history.json", rows)
    write_json(directory / "discarded-source-updates.json", discarded)
    write_json(directory / "native-verification.json", verified)
    return {"rows": len(rows), "segments": len(segments), **verified}


def render(directory, *, caption=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, segments = read_json(directory / "history.json"), read_json(directory / "lineage.json")
    # The configuration changes own the boundaries; never smooth across them.
    boundaries = [s["first_step"] + 1 for i, s in enumerate(segments) if i and
                  (s["judge_config"], s["training"]) != (segments[i - 1]["judge_config"], segments[i - 1]["training"])]
    for metric, (_, title, unit, limits) in PLOTS.items():
        fig, ax = plt.subplots(figsize=(10, 4))
        for start, stop in zip([1, *boundaries], [*boundaries, len(rows) + 1], strict=True):
            points = [row for row in rows if start <= row[AXIS] < stop and metric in row]
            ax.plot([r[AXIS] for r in points], [r[metric] for r in points], color="#0072B2", marker=".", linewidth=1)
        for boundary in boundaries:
            ax.axvline(boundary - .5, color="gray", linestyle="--", linewidth=.8)
        ax.set(title=title, xlabel="Saved optimizer update (one-based)", ylabel=unit, xlim=(1, len(rows)), ylim=limits)
        ax.grid(alpha=.2)
        fig.text(.5, .01, caption or "Dashed lines indicate judge or batch changes. Missing metrics remain missing.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .04, 1, 1))
        fig.savefig(directory / (metric.replace("/", "-") + ".png"), dpi=160)
        plt.close(fig)


def checked_prefix(history, expected):
    actual = [row for row in history if AXIS in row]
    if len(actual) > len(expected):
        raise ValueError("Unexpected additional stitched history")
    for index, row in enumerate(actual):
        if any(row.get(key) != value for key, value in expected[index].items()):
            raise ValueError("Published stitched history differs from the planned prefix")
    return len(actual)


def publish(directory, name, recover=False, *, context=None):
    import wandb

    rows, segments = read_json(directory / "history.json"), read_json(directory / "lineage.json")
    fingerprint = sha256(directory / "history.json")
    identity = {"history_sha256": fingerprint, "lineage_sha256": sha256(directory / "lineage.json"),
                "native_verification_sha256": sha256(directory / "native-verification.json"),
                "rows": len(rows), "run_path": "geney/tcs-async-rl/" + name}
    if context is not None:
        encoded = json.dumps(context, sort_keys=True, allow_nan=False).encode()
        identity["context_sha256"] = hashlib.sha256(encoded).hexdigest()
    pending = directory / "wandb-pending.json"
    if pending.exists() and read_json(pending) != identity:
        raise ValueError("Existing publication targets a different immutable history")
    if pending.exists() and not recover:
        raise ValueError("Publication already started; use explicit recovery")
    # A successful upload can precede history indexing. Never resend that upload.
    complete = directory / "wandb-upload-complete.json"
    if complete.exists():
        if read_json(complete) != identity:
            raise ValueError("Completed publication has a different identity")
        return verify_publication(directory, identity, rows)
    delivered = 0
    if recover:
        remote = wandb.Api().run(identity["run_path"])
        if remote.config["history_sha256"] != fingerprint:
            raise ValueError("Cannot resume a different reconstruction")
        if context is not None and remote.config.get("context_sha256") != identity["context_sha256"]:
            raise ValueError("Cannot resume with a different run description")
        delivered = checked_prefix(list(remote.scan_history(use_cache=False)), rows)
    write_json(pending, identity)
    client = directory / ".wandb-client"
    client.mkdir(exist_ok=True)
    config = {"history_sha256": fingerprint, "new_optimizer_updates": 0,
              "axis_definition": "history/update = original audit/optimizer_step + 1",
              "saved_history_points": len(rows), "segments": segments}
    if context is None:
        config["limitation"] = "Changing questions, judges and batch sizes. Training rewards alone cannot establish learning."
    else:
        config.update(context_sha256=identity["context_sha256"], setup=context["setup"], limitation=context["limitation"])
    run = wandb.init(entity="geney", project="tcs-async-rl", id=name, name=name,
                     group="tcs-training-history", job_type="history-reconstruction", dir=str(client),
                     resume="must" if recover else "never", mode="online",
                     config=config, notes=context["notes"] if context is not None else None)
    run.define_metric(AXIS)
    for prefix in ("audit", "return", "policy", "generation", "history"):
        run.define_metric(prefix + "/*", step_metric=AXIS)
    for row in rows[delivered:]:
        run.log(row)
    for path in [*directory.glob("*.json"), *directory.glob("*.png")]:
        if path.name == "wandb-pending.json":
            continue
        run.save(str(path), base_path=str(directory), policy="now")
        if path.suffix == ".png":
            run.summary["plots/" + path.stem] = wandb.Image(str(path))
    run.finish()
    write_json(complete, identity)
    return verify_publication(directory, identity, rows)


def verify_publication(directory, identity, rows):
    import wandb

    for attempt in range(6):
        remote = wandb.Api().run(identity["run_path"])
        points = checked_prefix(list(remote.scan_history(use_cache=False)), rows)
        if points == len(rows) and remote.state == "finished":
            break
        if attempt == 5:
            raise RuntimeError("W&B indexing is incomplete; recover without resending the completed upload")
        time.sleep(2)
    receipt = {**identity, "url": remote.url, "state": remote.state, "verified_points": points}
    write_json(directory / "wandb-receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "render", "publish"))
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--leaf")
    parser.add_argument("--iteration", type=int)
    parser.add_argument("--overrides", type=Path)
    parser.add_argument("--native-events", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    if args.action == "collect" and any(value is None for value in
                                        (args.runs, args.leaf, args.iteration, args.native_events)):
        parser.error("collect requires --runs, --leaf, --iteration and --native-events")
    if args.action == "publish" and not args.name:
        parser.error("publish requires --name")
    args.directory = args.directory.resolve()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.action == "collect":
        result = collect(args.directory, args.runs, args.leaf, args.iteration,
                         read_json(args.overrides) if args.overrides else {}, args.native_events)
    elif args.action == "render":
        render(args.directory)
        result = {"rendered": len(PLOTS)}
    else:
        result = publish(args.directory, args.name, args.recover)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
