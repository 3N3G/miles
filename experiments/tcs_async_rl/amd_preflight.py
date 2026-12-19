"""Render an AMD Slurm job, or execute it inside its allocation.

This job uses public model weights and synthetic token IDs. It makes no judge
calls and reads no private dataset. Rendering never submits a job.

    python3.12 -m experiments.tcs_async_rl.amd_preflight \
        --work-dir /work1/aviralkumar/geney/tcs-async-rl \
        --run-dir /work1/aviralkumar/geney/tcs-async-rl/runs/qualification-v1

Review the rendered Python batch file before passing it to sbatch. The caller
must create run-dir before submission because Slurm opens its output file first.
"""

import argparse
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

from experiments.tcs_async_rl.resource_estimate import model_inputs

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("qualification.proposed.json")
RAY_RUNTIME_PATH = "/tcs-ray"


def load_configs(path=CONFIG):
    qualification = json.loads(path.read_text())
    if "container_config" in qualification:
        qualification["container"] = json.loads((path.parent / qualification["container_config"]).read_text())[
            "container"
        ]
    training = json.loads((path.parent / qualification["training_config"]).read_text())
    return qualification, training


def _slurm_walltime(walltime):
    # Slurm rounds seconds upward. Whole minutes preserve a strict resource cap.
    hours, minutes, seconds = map(int, walltime.split(":"))
    if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError("Walltime must use nonnegative hours and minutes/seconds below 60")
    if hours == minutes == 0:
        raise ValueError("Slurm needs at least one minute within the approved walltime")
    return f"{hours:02d}:{minutes:02d}:00"


def render_job(*, repo, work_dir, run_dir, expected_commit, config_path=CONFIG):
    qualification, _ = load_configs(config_path)
    allocation = qualification["allocation"]
    for path in (repo, work_dir, run_dir, config_path):
        if any(char.isspace() for char in str(path)):
            raise ValueError("Slurm paths must not contain whitespace")
    argv = [
        qualification["host_python"],
        "-m",
        "experiments.tcs_async_rl.amd_preflight",
        "--config",
        str(config_path),
        "--work-dir",
        str(work_dir),
        "--run-dir",
        str(run_dir),
        "--expected-commit",
        expected_commit,
        "--run-in-allocation",
    ]
    return "\n".join(
        [
            f"#!{qualification['host_python']}",
            f"#SBATCH --job-name={qualification.get('job_name', 'tcs-amd-qualification')}",
            f"#SBATCH --partition={allocation['partition']}",
            f"#SBATCH --account={allocation['account']}",
            f"#SBATCH --qos={allocation['qos']}",
            f"#SBATCH --nodes={allocation['nodes']}",
            "#SBATCH --ntasks=1",
            f"#SBATCH --cpus-per-task={allocation.get('cpus_per_task', 1)}",
            "#SBATCH --exclusive",
            f"#SBATCH --time={_slurm_walltime(allocation['walltime'])}",
            f"#SBATCH --chdir={repo}",
            f"#SBATCH --output={run_dir}/slurm-%j.log",
            "import subprocess",
            f"subprocess.run({argv!r}, check=True)",
            "",
        ]
    )


def container_prefix(
    *, image, repo, work_dir, isolate_processes=False, runtime_dir=None, cache_namespace=None,
    compiler_cache_namespace=None, rocm_library_mode="host", disable_aiter_greedy_sample=False,
    disable_aiter=False
):
    if rocm_library_mode not in ("host", "container"):
        raise ValueError("Unknown ROCm library mode")
    cache = work_dir / "cache"
    gpu_cache = Path(image.name) / cache_namespace if cache_namespace else Path(image.name)
    compiler_cache = Path(image.name) / compiler_cache_namespace if compiler_cache_namespace else gpu_cache
    environment = {
        "PYTHONPATH": f"{repo}:/root/Megatron-LM:/sgl-workspace/sglang/python",
        "MILES_HARDWARE_PLATFORM": "rocm",
        "HF_HOME": str(cache / "huggingface"),
        "XDG_CACHE_HOME": str(cache),
        "TRITON_CACHE_DIR": str(cache / "triton" / compiler_cache),
        "AITER_JIT_DIR": str(cache / "aiter" / gpu_cache),
        "AITER_ROOT_DIR": str(cache / "aiter_cpp" / gpu_cache),
        "SGLANG_CACHE_DIR": str(cache / "sglang" / gpu_cache),
        "SGLANG_JIT_CACHE_DIR": str(cache / "sglang_jit" / gpu_cache),
        "FLYDSL_RUNTIME_CACHE_DIR": str(cache / "flydsl" / gpu_cache),
        "FLYDSL_AUTOTUNE_CACHE_DIR": str(cache / "flydsl_autotune" / gpu_cache),
        "MIOPEN_USER_DB_PATH": str(cache / "miopen_db" / gpu_cache),
        "MIOPEN_CUSTOM_CACHE_DIR": str(cache / "miopen_kernels" / gpu_cache),
        "TORCH_EXTENSIONS_DIR": str(cache / "torch_extensions" / gpu_cache),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "torch_inductor" / compiler_cache),
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if disable_aiter_greedy_sample:
        environment['SGLANG_DISABLE_AITER_GREEDY_SAMPLE'] = '1'
    if disable_aiter:
        environment['SGLANG_USE_AITER'] = '0'
    for key in (
        "SLURM_JOB_ID",
        "SLURM_JOB_PARTITION",
        "SLURM_JOB_NUM_NODES",
        "SLURM_JOB_NODELIST",
        "SLURM_CPUS_PER_TASK",
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ):
        if key in os.environ:
            environment[key] = os.environ[key]
    argv = [
        "apptainer",
        "exec",
        "--cleanenv",
        "--no-home",
        "--bind",
        f"{work_dir}:{work_dir}",
        "--bind",
        f"{repo}:{repo}",
        "--pwd",
        str(repo),
    ]
    if rocm_library_mode == "host":
        argv.insert(2, "--rocm")
    else:
        # Expose the allocated devices without injecting another ROCm userspace.
        argv += ["--bind", "/dev/kfd:/dev/kfd", "--bind", "/dev/dri:/dev/dri"]
    if isolate_processes:
        if runtime_dir is None:
            raise ValueError("Isolated RL requires a run-owned Ray runtime directory")
        argv.append("--pid")
        argv += ["--bind", f"{runtime_dir}:{RAY_RUNTIME_PATH}"]
        environment["RAY_TMPDIR"] = RAY_RUNTIME_PATH
        environment["TCS_HOST_PID_NAMESPACE"] = os.readlink("/proc/self/ns/pid")
    for key, value in environment.items():
        argv += ["--env", f"{key}={value}"]
    return argv + [str(image)]


def _public_environment():
    # Keep Slurm/device visibility and ordinary runtime configuration. No key
    # values are inspected, logged, persisted, or forwarded into the container.
    allowed = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH"}
    return {
        key: value
        for key, value in os.environ.items()
        if key in allowed or key.startswith(("SLURM_", "ROCR_VISIBLE_", "HIP_VISIBLE_", "CUDA_VISIBLE_"))
    }


def _record_stage(run_dir, record):
    with (run_dir / "stages.jsonl").open("a") as output:
        output.write(json.dumps(record) + "\n")
        output.flush()
        os.fsync(output.fileno())


def _run(stage, argv, *, run_dir, env):
    print(f"[{stage}] {shlex.join(map(str, argv))}", flush=True)
    started = time.monotonic()
    record = {
        "stage": stage,
        "started_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "argv": list(map(str, argv)),
    }
    # Persist before launch: a killed or hung process still leaves its active stage.
    _record_stage(run_dir, {**record, "event": "started"})
    result = None
    try:
        with (run_dir / f"{stage}.log").open("w") as log:
            result = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            raise RuntimeError(f"Stage {stage} failed ({result.returncode}); see {stage}.log")
        if stage == "lm-head-98k" and "OOM" in (run_dir / f"{stage}.log").read_text():
            raise RuntimeError("The benchmark caught an out-of-memory error; qualification failed")
    except BaseException as error:
        _record_stage(
            run_dir,
            {
                **record,
                "event": "failed",
                "elapsed_seconds": time.monotonic() - started,
                "returncode": result.returncode if result is not None else None,
                "error_type": type(error).__name__,
            },
        )
        raise
    _record_stage(
        run_dir,
        {
            **record,
            "event": "succeeded",
            "elapsed_seconds": time.monotonic() - started,
            "returncode": result.returncode,
        },
    )


def check_container_storage(qualification, work_dir, sif, sandbox):
    cached = sif.is_file() and (sandbox / ".miles-ready").is_file()
    free = shutil.disk_usage(work_dir).free
    # RL rechecks its checkpoint-specific requirement before model startup.
    # The original image-download allowance is still required for provisioning.
    if (qualification.get("mode") != "rl_smoke" or not cached) and free < qualification["container"][
        "minimum_free_bytes"
    ]:
        raise RuntimeError("Insufficient filesystem space for container preparation; also check the lab quota")
    return {"cached_image": cached, "shared_free_bytes": free}


def run_in_allocation(*, config_path, work_dir, run_dir, expected_commit=None):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU preparation must run through Slurm")
    qualification, training = load_configs(config_path)
    if os.environ.get("SLURM_JOB_PARTITION") != qualification["allocation"]["partition"]:
        raise RuntimeError("This job requires the configured MI350 partition")
    if not run_dir.is_relative_to(work_dir):
        raise ValueError("run-dir must be within work-dir so the container can write it")
    work_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "manifest.json").exists():
        raise RuntimeError("Use a fresh run directory; existing evidence will not be overwritten")
    digest = qualification["container"]["uri"].split("sha256:")[1]
    image_dir = work_dir / "containers"
    sif = image_dir / f"{digest}.sif"
    sandbox = image_dir / f"{digest}.sandbox"
    image_storage = check_container_storage(qualification, work_dir, sif, sandbox)
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    if not expected_commit or commit != expected_commit:
        raise RuntimeError("Checkout changed since batch-file review; render and review a new batch file")
    if subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Use a clean, committed checkout")
    manifest = {
        "started_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "job_id": os.environ["SLURM_JOB_ID"],
        "commit": commit,
        "qualification": qualification,
        "training_proposal": training,
        "qualification_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "scope": qualification.get("scope"),
        "image_storage": image_storage,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env = _public_environment()
    env["APPTAINER_CACHEDIR"] = str(work_dir / "cache" / "apptainer")
    env["APPTAINER_TMPDIR"] = str(work_dir / "tmp")
    for key in ("APPTAINER_CACHEDIR", "APPTAINER_TMPDIR"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(exist_ok=True)
    if not sif.exists():
        temporary = sif.with_suffix(".partial.sif")
        _run(
            "pull",
            ["apptainer", "pull", "--force", str(temporary), qualification["container"]["uri"]],
            run_dir=run_dir,
            env=env,
        )
        temporary.rename(sif)
    # Sandbox extraction makes image files owned by the ordinary cluster user.
    # In particular, /root/Megatron-LM is then readable without fakeroot/subuids.
    if not (sandbox / ".miles-ready").exists():
        if sandbox.exists():
            raise RuntimeError("Incomplete sandbox exists; inspect it and choose a fresh work directory")
        _run("sandbox", ["apptainer", "build", "--sandbox", str(sandbox), str(sif)], run_dir=run_dir, env=env)
        (sandbox / ".miles-ready").touch()
    _run_gpu_checks(
        sandbox=sandbox,
        work_dir=work_dir,
        run_dir=run_dir,
        config_path=config_path,
        qualification=qualification,
        training=training,
        env=env,
    )
    (run_dir / "completed.json").write_text(
        json.dumps(
            {
                "completed_at": datetime.datetime.now(datetime.UTC).isoformat(),
                "full_training_qualified": False,
            }
        )
        + "\n"
    )


def _sample_vram(run_dir, stop, *, drm=Path("/sys/class/drm")):
    """Read the allocation's local counters without repeatedly launching Slurm steps."""
    cards = sorted(drm.glob("card[0-9]*/device/mem_info_vram_used"))
    with (run_dir / "trainer-vram.jsonl").open("a", buffering=1) as output:
        while not stop.is_set():
            row = {"at_utc": datetime.datetime.now(datetime.UTC).isoformat()}
            try:
                row["used_bytes"] = {path.parents[1].name: int(path.read_text()) for path in cards}
            except (OSError, ValueError) as error:
                row["error"] = type(error).__name__
            print(json.dumps(row), file=output)
            stop.wait(2)


def _run_gpu_checks(*, sandbox, work_dir, run_dir, config_path, qualification, training, env):
    runtime_dir = None
    isolate_processes = qualification.get("mode") in ("rl_smoke", "training_arguments")
    if isolate_processes:
        runtime_dir = run_dir / "ray"
        runtime_dir.mkdir(exist_ok=True)
    library_mode = qualification.get("rocm_library_mode", "host")
    cache_namespace = qualification["allocation"]["partition"] + ("-container" if library_mode == "container" else "")
    prefix = container_prefix(
        image=sandbox,
        repo=ROOT,
        work_dir=work_dir,
        isolate_processes=isolate_processes,
        runtime_dir=runtime_dir,
        cache_namespace=cache_namespace,
        rocm_library_mode=library_mode,
    )
    if qualification.get("mode") == "runtime_comparison":
        _run_runtime_comparison(
            sandbox=sandbox, work_dir=work_dir, run_dir=run_dir, qualification=qualification, env=env
        )
        return
    if qualification.get("mode") in ("group_inference_vllm", "policy_reference"):
        serving = (
            load_configs(config_path.parent / qualification["group_config"])[0]
            if qualification["mode"] == "policy_reference"
            else qualification
        )
        image, digest = _verified_control_image(serving["control_image"])
        (run_dir / "runtime-image.json").write_text(json.dumps({"path": str(image), "sha256": digest}) + "\n")
        prefix = container_prefix(
            image=image, repo=ROOT, work_dir=work_dir, cache_namespace=qualification["allocation"]["partition"]
        )
        _run(
            "torch-kernels",
            prefix
            + [
                "python3",
                "-m",
                "experiments.tcs_async_rl.compatibility_probe",
                "--phase",
                "torch-only",
                "--run-dir",
                str(run_dir),
            ],
            run_dir=run_dir,
            env=env,
        )
        model = training["model"]
        model_dir = work_dir / "models" / f"Qwen3.5-4B-{model['revision']}"
        reference = qualification["mode"] == "policy_reference"
        _run(
            "policy-reference" if reference else "group-inference",
            prefix
            + [
                "python3",
                "-m",
                "experiments.tcs_async_rl.policy_reference" if reference else "experiments.tcs_async_rl.vllm_group",
                "--config",
                str(config_path),
                "--model-dir",
                str(model_dir),
                "--run-dir",
                str(run_dir),
            ],
            run_dir=run_dir,
            env=env,
        )
        return
    if qualification.get("mode") == "compatibility":
        for phase in ("torch-only", "after-engine-import"):
            _run(
                phase,
                prefix
                + [
                    "python3",
                    "-m",
                    "experiments.tcs_async_rl.compatibility_probe",
                    "--phase",
                    phase,
                    "--run-dir",
                    str(run_dir),
                ],
                run_dir=run_dir,
                env=env,
            )
        return
    if qualification.get("mode") == "training_imports":
        # Parse help only. This starts no Ray cluster and performs no training.
        _run("training-help", prefix + ["python3", "train_async.py", "--help"], run_dir=run_dir, env=env)
        return
    if qualification.get("mode") == "training_arguments":
        _run(
            "native-config-regression",
            prefix
            + [
                "python3",
                "-m",
                "pytest",
                "-q",
                "tests/fast/utils/hf_utils/test_config.py",
                "--confcutdir=tests/fast/utils/hf_utils",
                "-k",
                "native_support",
                "-p",
                "no:cacheprovider",
            ],
            run_dir=run_dir,
            env=env,
        )
        _run(
            "training-arguments",
            prefix
            + [
                "python3",
                "-m",
                "experiments.tcs_async_rl.rl_smoke",
                "--config",
                str(config_path.parent / qualification["rl_config"]),
                "--work-dir",
                str(work_dir),
                "--run-dir",
                str(run_dir),
                "--validate-arguments-only",
            ],
            run_dir=run_dir,
            env=env,
        )
        return
    if qualification.get("mode") == "group_inference":
        _run_group_check(
            prefix=prefix, work_dir=work_dir, run_dir=run_dir, config_path=config_path, training=training, env=env
        )
        return
    if qualification.get("mode") == "rl_smoke":
        _run("training-help", prefix + ["python3", "train_async.py", "--help"], run_dir=run_dir, env=env)
        command = prefix + [
            "python3",
            "-m",
            "experiments.tcs_async_rl.rl_smoke",
            "--config",
            str(config_path),
            "--work-dir",
            str(work_dir),
            "--run-dir",
            str(run_dir),
        ]
        _run("training-arguments", command + ["--validate-arguments-only"], run_dir=run_dir, env=env)
        if not qualification.get("verify_tiled_head"):
            _run("rl-smoke", command, run_dir=run_dir, env=env)
            return
        args = training["miles_args"] | qualification["overrides"]
        if (args["log_probs_backend"], args["tensor_model_parallel_size"], args["sequence_parallel"]) != (
            "fused_lm_head", 2, True
        ):
            raise ValueError("Expected a tiled head with two-way tensor and sequence parallelism")
        _run(
            "tiled-head-parity",
            prefix + ["python3", "-m", "pytest", "-q", "--noconftest", "-p", "no:cacheprovider",
                      "tests/fast-gpu/test_fused_lm_head.py::test_fused_lm_head[tp2_sp]"],
            run_dir=run_dir, env=env,
        )
        stop = threading.Event()
        sampler = threading.Thread(target=_sample_vram, args=(run_dir, stop), daemon=True)
        sampler.start()
        try:
            _run("rl-smoke", command, run_dir=run_dir, env=env)
        finally:
            stop.set()
            sampler.join(timeout=5)
        return
    module = ["python3", "-m", "experiments.tcs_async_rl.gpu_qualification"]
    _run(
        "imports",
        prefix + module + ["imports", "--run-dir", str(run_dir), "--config", str(config_path)],
        run_dir=run_dir,
        env=env,
    )
    gpus = qualification["allocation"]["gpus"]
    _run(
        "collective",
        prefix
        + [
            "torchrun",
            "--standalone",
            f"--nproc-per-node={gpus}",
            "-m",
            "experiments.tcs_async_rl.gpu_qualification",
            "collective",
        ],
        run_dir=run_dir,
        env=env,
    )
    _run("training-help", prefix + ["python3", "train_async.py", "--help"], run_dir=run_dir, env=env)
    model = training["model"]
    model_dir = work_dir / "models" / f"Qwen3.5-4B-{model['revision']}"
    _run(
        "model",
        prefix + ["hf", "download", model["repo_id"], "--revision", model["revision"], "--local-dir", str(model_dir)],
        run_dir=run_dir,
        env=env,
    )
    _run(
        "lm-head-correctness",
        prefix + ["python3", "-m", "pytest", "-q", "tests/fast-gpu/test_fused_lm_head.py"],
        run_dir=run_dir,
        env=env,
    )
    geometry = model_inputs(training, base_dir=config_path.parent)
    actor = training["miles_args"]
    _run(
        "lm-head-98k",
        prefix
        + [
            "python3",
            "tests/manual/bench_fused_lm_head.py",
            "--rows",
            str(actor["seq_length"]),
            "--hidden",
            str(geometry["hidden_size"]),
            "--vocab-shard",
            str(geometry["vocab_size"] // actor["tensor_model_parallel_size"]),
            "--tiles",
            str(actor["log_probs_chunk_size"]),
            "--skip-torch",
        ],
        run_dir=run_dir,
        env=env,
    )
    _run(
        "inference",
        prefix
        + module
        + ["inference", "--model-dir", str(model_dir), "--config", str(config_path), "--run-dir", str(run_dir)],
        run_dir=run_dir,
        env=env,
    )


def _verified_control_image(control_config):
    control = Path(control_config["path"])
    with control.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != control_config["sha256"]:
        raise ValueError("Existing control image changed; do not use an unverified runtime")
    return control, digest


def _run_runtime_comparison(*, sandbox, work_dir, run_dir, qualification, env):
    control, digest = _verified_control_image(qualification["control_image"])
    results = []
    cases = (
        ("primary-host", sandbox, "host"),
        ("primary-container", sandbox, "container"),
        ("control-host", control, "host"),
    )
    for label, image, mode in cases:
        directory = run_dir / label
        directory.mkdir(exist_ok=True)
        prefix = container_prefix(
            image=image,
            repo=ROOT,
            work_dir=work_dir,
            cache_namespace=qualification["allocation"]["partition"] + "-" + mode,
            rocm_library_mode=mode,
        )
        try:
            _run(
                label,
                prefix
                + [
                    "python3",
                    "-m",
                    "experiments.tcs_async_rl.compatibility_probe",
                    "--phase",
                    "torch-only",
                    "--run-dir",
                    str(directory),
                ],
                run_dir=run_dir,
                env=env,
            )
            passed = True
        except RuntimeError:
            passed = False
        results.append({"case": label, "image": str(image), "library_mode": mode, "passed_basic_kernels": passed})
        (run_dir / "runtime-comparison.json").write_text(
            json.dumps({"control_image_sha256": digest, "cases": results}, indent=2) + "\n"
        )
    if not any(case["passed_basic_kernels"] for case in results):
        raise RuntimeError("No tested runtime passed basic GPU kernels; inspect each preserved result")


def _run_group_check(*, prefix, work_dir, run_dir, config_path, training, env):
    _run(
        "engine-import",
        prefix
        + [
            "python3",
            "-c",
            "from sglang.srt.entrypoints.engine import Engine; from aiter.jit.core import get_user_jit_dir; import torch; x=torch.ones((16,16), device='cuda', dtype=torch.bfloat16); y=x@x; torch.cuda.synchronize(); assert bool((y==16).all()); print('AITER_JIT_DIR=' + get_user_jit_dir()); print('Engine import and BF16 matmul OK')",
        ],
        run_dir=run_dir,
        env=env,
    )
    model = training["model"]
    model_dir = work_dir / "models" / f"Qwen3.5-4B-{model['revision']}"
    _run(
        "model",
        prefix + ["hf", "download", model["repo_id"], "--revision", model["revision"], "--local-dir", str(model_dir)],
        run_dir=run_dir,
        env=env,
    )
    _run(
        "group-inference",
        prefix
        + [
            "python3",
            "-m",
            "experiments.tcs_async_rl.group_inference",
            "--model-dir",
            str(model_dir),
            "--config",
            str(config_path),
            "--run-dir",
            str(run_dir),
        ],
        run_dir=run_dir,
        env=env,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-in-allocation", action="store_true")
    parser.add_argument("--expected-commit")
    args = parser.parse_args()
    paths = {
        "config_path": args.config.resolve(),
        "work_dir": args.work_dir.resolve(),
        "run_dir": args.run_dir.resolve(),
    }
    if args.run_in_allocation:
        run_in_allocation(**paths, expected_commit=args.expected_commit)
    else:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        print(render_job(repo=ROOT, expected_commit=commit, **paths), end="")


if __name__ == "__main__":
    main()
