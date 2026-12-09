"""Record hourly queue forecasts for one owned job without waking its agent.

This recipe is qualified only for one eight-GPU MI350 node. Single-GPU nodes
cannot run its topology, and other GPU types have not passed this qualification.
This observer never submits, cancels or modifies a job.
"""

import argparse
import datetime
import json
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl.auto_rl import save


def watch(directory):
    receipt = json.loads((directory / "submission.json").read_text())
    config = json.loads((directory / "approved-config.json").read_text())
    if config["allocation"]["partition"] != "mi3508x" or config["allocation"]["gpus"] != 8:
        raise ValueError("Queue comparison must match the frozen qualified MI350 topology")
    previous = 0
    while True:
        path = directory / "handoff-state.json"
        state = json.loads(path.read_text()) if path.exists() else None
        if state is not None:
            if state["job_id"] != receipt["job_id"]:
                raise ValueError("Queue observer does not match its owned job")
            if state["scheduler"]["state"] not in {"PENDING", "CONFIGURING", "REQUEUED", "UNKNOWN"}:
                return
        if time.monotonic() - previous >= 3600:
            previous = time.monotonic()
            job = receipt["job_id"]
            if not job.isdigit():
                raise ValueError("Expected a numeric owned job ID")
            code = (
                "import subprocess,json,datetime; "
                "print(json.dumps({'cluster_time':datetime.datetime.now().astimezone().isoformat(),"
                "'forecast':subprocess.check_output(['squeue','--start','-j'," + repr(job) + ",'-h','-o','%i %T %S %R'],text=True),"
                "'capacity':subprocess.check_output(['sinfo','-p','mi3508x,mi3258x,mi3008x,mi3501x','-h','-o','%P %a %l %D %t'],text=True)}))"
            )
            try:
                result = subprocess.check_output(["ssh", "amd", "python3 -"], input=code, text=True, timeout=45)
                value = {"observed_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                         "job_id": job, **json.loads(result), "qualified_partitions": ["mi3508x"],
                         "comparison": "Only mi3508x fits the qualified eight-GPU topology. Other GPU types are unqualified; mi3501x has one GPU. No compatible alternative queue exists in this recipe.",
                         "job_changes": 0}
                save(directory / "queued-capacity-latest.json", value)
                with (directory / "queued-capacity-history.jsonl").open("a") as log:
                    log.write(json.dumps(value) + "\n")
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                save(directory / "queued-capacity-error.json", {"error_type": type(error).__name__})
        time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    watch(parser.parse_args().directory)
