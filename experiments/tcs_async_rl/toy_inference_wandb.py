"""Label inherited source history on a zero-update reload probe without resending rows."""

import argparse
import json
import time
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.native_metrics import read_native_metrics
from experiments.tcs_async_rl.toy_finalize_inference import verify_zero_updates


def annotate(directory):
    import wandb  # Use the same isolated VM SDK as the single native writer.

    verify_zero_updates(directory)
    config = json.loads((directory / "approved-config.json").read_text())
    source = config["evaluation_source"]
    original = directory.parent / source["run"]
    expected = [(row["optimizer_step"], row["rollout/episode_raw_reward"])
                for row in read_native_metrics(original, allow_pending=True, require_publication=True)
                if row["optimizer_step"] <= source["checkpoint_iteration"]]
    resolved = json.loads((directory / "resolved-config.json").read_text())
    args = resolved["args"]
    path = f"{args['wandb_team']}/{args['wandb_project']}/{resolved['run_id']}-native"
    remote = wandb.Api().run(path)
    state = remote.state
    if state != "finished":
        raise ValueError("Only annotate a completed inference probe's accidental inherited history")
    rows = list(remote.scan_history(keys=["audit/optimizer_step", "audit/rollout/episode_raw_reward"], use_cache=False))
    actual = [(row["audit/optimizer_step"], row["audit/rollout/episode_raw_reward"]) for row in rows]
    if actual != expected:
        raise ValueError("Unexpected history differs from the source checkpoint's inherited metric rows")
    payload = {"evaluation_only": True, "actual_new_optimizer_updates": 0,
               "inherited_history_rows": len(actual), "source_run": source["run"],
               "source_checkpoint_iteration": source["checkpoint_iteration"],
               "reason": "The original monitor counted checkpoint-restored events. All optimizer timestamps predate this submission."}
    remote.name = "[INFERENCE ONLY] checkpoint reload"
    remote.config["inference_only_history_repair"] = payload
    remote.summary["monitor/completed_updates"] = 0
    remote.summary["diagnostic/actual_new_optimizer_updates"] = 0
    remote.summary["diagnostic/inherited_history_rows"] = len(actual)
    remote.summary.update()
    remote.update()
    for attempt in range(30):
        after = wandb.Api().run(path)
        if (after.config.get("inference_only_history_repair") == payload
                and after.summary.get("monitor/completed_updates") == 0 and after.state == state):
            break
        if attempt < 29:
            time.sleep(3)
    else:
        raise RuntimeError("Inference-only annotation has not passed fresh API readback")
    proof = {"url": after.url, "verified": True, "state_preserved": state,
             "new_history_rows_sent": 0, **payload}
    write_json(directory / "inherited-history-annotation.json", proof)
    receipt = json.loads((directory / "wandb-live-metrics.before_inherited_metric_repair.json").read_text())
    receipt.update(verified_points=0, actual_new_optimizer_updates=0, inherited_history_rows=len(actual),
                   history_origin="checkpoint source events, explicitly annotated")
    write_json(directory / "wandb-live-metrics.json", receipt)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    print(json.dumps(annotate(parser.parse_args().directory)))
