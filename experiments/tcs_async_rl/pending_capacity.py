"""Record compatible AMD capacity while an approved screen waits, without changing jobs."""

import datetime
import json
import subprocess

from experiments.tcs_async_rl.auto_rl import save


def review_pending_capacity(directory, config, job_id, *, interval_seconds=600):
    if config["allocation"]["partition"] != "mi3508x":
        raise ValueError("This capacity check covers only the approved eight-MI350 allocation")
    receipt = directory / "pending-capacity.json"
    now = datetime.datetime.now(datetime.UTC)
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if (now - datetime.datetime.fromisoformat(previous["observed_at_utc"])).total_seconds() < interval_seconds:
            return previous
    if not job_id.isdigit():
        raise ValueError("Expected a numeric Slurm job ID")
    # All four qualified eight-MI350 nodes share this partition. Other known
    # queues change required hardware/topology or use an unqualified image.
    command = (
        f"squeue --start -j {job_id} -o '%.18i %.12T %.20S %.22R'; "
        "sinfo -p mi3508x -N -o '%N %T %G'; "
        "squeue -p mi3508x -t RUNNING -o '%.18i %.10M %.10l %.22N'"
    )
    result = subprocess.run(["ssh", "amd", command], capture_output=True, text=True, timeout=40, check=True)
    value = {
        "observed_at_utc": now.isoformat(),
        "job_id": job_id,
        "eligible_partition": "mi3508x",
        "compatible_alternative_queues": [],
        "reason": "All qualified single-node eight-MI350 GPUs are in mi3508x. No compatible alternate queue is known.",
        "scheduler_output": result.stdout,
        "scheduler_stderr": result.stderr,
        "job_mutations": 0,
    }
    save(receipt, value)
    with (directory / "pending-capacity.jsonl").open("a") as output:
        output.write(json.dumps(value) + "\n")
    return value
