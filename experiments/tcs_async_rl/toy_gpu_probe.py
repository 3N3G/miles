"""Bounded Torch qualification with host versus container ROCm user libraries."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from experiments.tcs_async_rl.amd_preflight import container_prefix
from experiments.tcs_async_rl.gsm8k_artifacts import write_json

IMAGE = "25597c01ab3fc8e77bfeb48434262c535080dc6857c8d591165b4b9304425019.sandbox"


def inside(directory, mode):
    import torch

    result = {"torch": torch.__version__, "hip": torch.version.hip, "mode": mode,
              "compiled_architectures": torch.cuda.get_arch_list(), "passed": False}
    path = directory / f"torch-{mode}.json"
    write_json(path, result)
    try:
        result["device"] = str(torch.cuda.get_device_properties(0))
        write_json(path, result)
        value = torch.empty((256, 256), device="cuda", dtype=torch.bfloat16)
        value.normal_()
        torch.cuda.synchronize()
        result["normal_passed"] = True
        write_json(path, result)
        value.requires_grad_(True)
        loss = (value @ value.T).float().square().mean()
        loss.backward()
        torch.cuda.synchronize()
        result.update(passed=bool(torch.isfinite(loss).item() and torch.isfinite(value.grad).all().item()),
                      loss=float(loss.item()), backward_passed=True)
    except Exception as error:
        result.update(error_type=type(error).__name__, error=str(error))
    write_json(path, result)
    print(json.dumps(result), flush=True)
    return 0 if result["passed"] else 1


def host(directory, work_dir):
    runtime = directory / "ray"
    runtime.mkdir(exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    results = []
    for mode in ("host", "container"):
        prefix = container_prefix(image=work_dir / "containers" / IMAGE, repo=repo, work_dir=work_dir,
                                  isolate_processes=True, runtime_dir=runtime, cache_namespace="mi3001x-probe",
                                  rocm_library_mode=mode)
        command = prefix + ["python3", "-m", "experiments.tcs_async_rl.toy_gpu_probe",
                            "--directory", str(directory), "--inside", "--mode", mode]
        with (directory / f"torch-{mode}.log").open("w") as stream:
            try:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=65)
                results.append({"mode": mode, "returncode": result.returncode})
            except subprocess.TimeoutExpired:
                results.append({"mode": mode, "timeout_seconds": 65})
    write_json(directory / "probe-complete.json", {"modes": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--inside", action="store_true")
    parser.add_argument("--mode", choices=("host", "container"))
    args = parser.parse_args()
    if args.inside:
        sys.exit(inside(args.directory, args.mode))
    host(args.directory, args.work_dir)
