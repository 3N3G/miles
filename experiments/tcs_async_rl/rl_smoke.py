"""Run an approved bounded TCS training snapshot inside an isolated AMD allocation.

The host preflight owns Slurm/container preparation. Existing command_utils owns
checkpoint conversion and Ray. This module never transfers API credentials.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shlex
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.cap_penalty import validate_launch_args
from experiments.tcs_async_rl.checkpoint_policy import check_storage
from experiments.tcs_async_rl.group_inference import load_input, sampling_parameters
from experiments.tcs_async_rl.judge_comparison import judge_settings
from experiments.tcs_async_rl.resource_estimate import model_inputs
from experiments.tcs_async_rl.reward_hook import REWARD_PROTOCOL_VERSION, prepare_smoke_row, question_key
from experiments.tcs_async_rl.rl_artifacts import export_rollouts
from experiments.tcs_async_rl.rl_inputs import is_heldout_screen, read_bundle
from experiments.tcs_async_rl.run_setup import freeze_judge_setup


def validate_group_gate(grades, expected_samples, *, expected_sampling=None, policy="complete_only"):
    if policy not in ("complete_only", "recorded_caps_judged_v1"):
        raise ValueError("Unknown diagnostic qualification policy")
    if expected_sampling is not None and grades.get("generation_sampling") != expected_sampling:
        raise ValueError("Diagnostic gate does not match the training sampling parameters")
    scores = grades["scores_by_case"]
    candidates = [scores[key] for key in sorted(scores) if key.startswith("sample-")]
    if grades["scored_responses"] != expected_samples or len(candidates) != expected_samples:
        raise ValueError("The complete diagnostic response group must be graded first")
    missing = grades["incomplete_or_empty_final_answers"]
    if missing and policy == "recorded_caps_judged_v1":
        caps = grades.get("recorded_cap_judgments", [])
        if grades.get("qualification_policy") != policy or len(caps) != missing:
            raise ValueError("Missing finals need actual recorded-cap judgments")
        if len({cap["case"] for cap in caps}) != missing:
            raise ValueError("Duplicate cap qualification cases")
        for cap in caps:
            if (
                cap["finish_reason"].get("type") != "length"
                or cap["generated_tokens"] != grades["generation_sampling"]["max_new_tokens"]
                or cap["finish_reason"].get("length") != cap["generated_tokens"]
                or cap["scores"] != [0, 0]
                or scores.get(cap["case"]) != 0
                or len(cap.get("receipts", [])) != 2
            ):
                raise ValueError("Cap qualification is not an actual empty-answer judgment at the declared limit")
    elif missing:
        raise ValueError("Diagnostic requires completed answers")
    if len(set(candidates)) < 2:
        raise ValueError("Diagnostic requires completed answers and non-constant real rubric rewards")
    if [scores.get(key) for key in ("control-reference", "control-empty", "control-irrelevant")] != [7, 0, 0]:
        raise ValueError("Rubric controls did not pass")
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 7 for value in candidates
    ):
        raise ValueError("Diagnostic grades are outside the supplied rubric")


def initial_optimizer_updates(config):
    if config.get("evaluation_only") and config.get("evaluation_source"):
        return config["evaluation_source"]["checkpoint_iteration"] + 1
    return config["resume"]["iteration"] + 1 if config.get("resume") else 0


def resolved_args(config, training, *, work_dir, run_dir, run_id):
    args = {**training["miles_args"], **config["overrides"]}
    validate_launch_args(args)
    model = training["model"]
    model_name = model["repo_id"].split("/")[-1] + "-" + model["revision"]
    hf = work_dir / "models" / model_name
    conversion_name = (
        model_name
        + "_"
        + "_".join(
            f"{short}{args[key]}"
            for short, key in (
                ("mtp", "mtp_num_layers"),
                ("tp", "tensor_model_parallel_size"),
                ("pp", "pipeline_model_parallel_size"),
                ("cp", "context_parallel_size"),
            )
        )
    )
    args.update(
        hf_checkpoint=str(hf),
        ref_load=str(work_dir / "models" / (conversion_name + "_torch_dist")),
        load=str(run_dir / "checkpoints"),
        save=str(run_dir / "checkpoints"),
        prompt_data=str(run_dir / "input.jsonl"),
        wandb_dir=str(run_dir / "wandb"),
        wandb_group=run_id,
        wandb_run_id=run_id,
        tb_project_name=str(run_dir / "tensorboard"),
        tb_experiment_name=run_id,
        # Keep audit events outside excluded model checkpoint directories.
        save_debug_event_data=str(run_dir / "events"),
        save_debug_rollout_data=str(run_dir / "rollout_data" / "rollout-{rollout_id}.pt"),
    )
    if config.get("resume"):
        # The used checkpoint remains read-only. New checkpoints belong to this
        # attempt, and scope.optimizer_updates counts only new optimizer steps.
        args["load"] = config["resume"]["checkpoint_root"]
        args["num_rollout"] = initial_optimizer_updates(config) + config["scope"]["optimizer_updates"]
    if any(value is None for value in args.values()):
        raise ValueError("Every Miles argument must be resolved before submission")
    return args, conversion_name


def native_argv(args):
    argv = []
    for key, value in args.items():
        if value is False:
            continue
        argv.append("--" + key.replace("_", "-"))
        if isinstance(value, list):
            argv.extend(str(item) for item in value)
        elif value is not True:
            argv.append(json.dumps(value, separators=(",", ":")) if isinstance(value, dict) else str(value))
    return argv


def validate_judge_qualification(config, config_dir):
    qualification = config["judge_qualification"]
    runtime_file = config_dir / config["judge_config"]
    runtime = json.loads(runtime_file.read_text())
    for path, expected in (
        (runtime_file, qualification["runtime_config_sha256"]),
        (config_dir / config["training_config"], qualification["training_config_sha256"]),
        (config_dir / runtime["prompt_file"], qualification["prompt_sha256"]),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Selected judge runtime differs from the frozen qualified recipe")
    if runtime["grading_method"] != "reference_guided" or runtime["training_config"] != config["training_config"]:
        raise ValueError("Training and scoring must use the same selected judge")
    documents = {}
    for name in ("selection", "comparison", "controls"):
        item = qualification[name]
        path = config_dir / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Judge qualification differs from the approved frozen evidence")
        documents[name] = json.loads(path.read_text())
    selected = documents["selection"]["selected_method"]
    accepted = False
    if "user_acceptance" in qualification:
        evidence = qualification["user_acceptance"]
        path = config_dir / evidence["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["sha256"]:
            raise ValueError("Judge acceptance differs from the frozen user decision")
        decision = json.loads(path.read_text())
        runtime_judge = judge_settings(runtime_file, runtime)
        accepted = (
            decision.get("decision") == "approved_launch_with_observed_judge_limitations"
            and decision.get("prompt_sha256") == qualification["prompt_sha256"]
            and decision.get("judge_model") == runtime_judge["primary_model"]
            and decision.get("reasoning_effort") == runtime_judge["reasoning_effort"]
            and (decision.get("questions") == config["scope"]["prompt_count"]
                 or is_heldout_screen(config))
            and bool(decision.get("user_statement"))
        )
        if not accepted:
            raise ValueError("User acceptance does not match this prompt and training scope")
    if (
        selected != "reference_guided"
        or not (documents["comparison"][selected]["passes_observed_gate"] or accepted)
        or documents["controls"]["failures"]
    ):
        raise ValueError("The selected judge did not pass its frozen agreement and control gates")
    return config_dir / qualification["selection"]["file"]


def wait_for_judge(url, expected_key, *, judge, seconds=600):
    health = url.rsplit("/", 1)[0] + "/health"
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health, timeout=5) as response:
                status = json.load(response)
            if status.get("question_key") != expected_key or status.get("ready") is not True:
                raise ValueError("Reward service does not match the approved question")
            if status.get("protocol_version") != REWARD_PROTOCOL_VERSION:
                raise ValueError("Reward service does not implement the expected generator finish handling")
            if (
                status.get("model") != judge["primary_model"]
                or status.get("reasoning_effort") != judge["reasoning_effort"]
            ):
                raise ValueError("Reward service changed the approved judge or effort")
            print("VM reward tunnel ready", flush=True)
            return
        except (urllib.error.URLError, TimeoutError):
            print("Waiting for VM reward tunnel", flush=True)
            time.sleep(10)
    raise RuntimeError("Reward tunnel was not available within ten minutes")


def main():
    # GPU/runtime dependencies stay out of the CPU configuration and gate checks.
    import torch
    from transformers import AutoTokenizer

    from miles.utils.external_utils import command_utils as U
    from miles.utils.external_utils.command_utils.common import train_env_vars

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--validate-arguments-only", action="store_true")
    cli = parser.parse_args()
    config, training = load_configs(cli.config)
    if not os.environ.get("SLURM_JOB_ID") or not torch.version.hip:
        raise RuntimeError("Requires a ROCm Slurm allocation")
    # Broad upstream launcher cleanup is safe only inside our private PID namespace.
    host_pid_namespace = os.environ.get("TCS_HOST_PID_NAMESPACE")
    if not host_pid_namespace or os.readlink("/proc/self/ns/pid") == host_pid_namespace:
        raise RuntimeError("Host preflight must verify a private PID namespace before Ray cleanup")
    # Conversion precedes Ray submission. Reuse its Megatron communication defaults here too.
    os.environ.update(
        train_env_vars(
            SimpleNamespace(train_backend_fsdp=False, extra_env_vars={}),
            {},
            config=U.ExecuteTrainConfig(output_dir=str(cli.run_dir)),
        )
    )
    inputs = model_inputs(training, base_dir=cli.config.parent)
    space = check_storage(config, cli.run_dir, inputs["text_parameters"] + inputs["mtp_parameters"], cli.work_dir)
    (cli.run_dir / "checkpoint-storage-at-allocation.json").write_text(json.dumps(space, indent=2) + "\n")
    if cli.validate_arguments_only:
        from miles.utils.arguments import parse_args
        from miles.utils.external_utils.model_args_utils import load_model_args

        args, _ = resolved_args(
            config, training, work_dir=cli.work_dir, run_dir=cli.run_dir, run_id="tcs-argument-check"
        )
        sys.argv = [sys.argv[0], *shlex.split(load_model_args("qwen3.5-4B")), *native_argv(args)]
        parsed = parse_args()
        (cli.run_dir / "validated-native-arguments.json").write_text(
            json.dumps({"requested": args, "validated": vars(parsed), "optimizer_updates": 0}, indent=2, default=str)
            + "\n"
        )
        print("Native argument validation and private PID namespace passed. No launcher started.", flush=True)
        return
    if torch.cuda.device_count() != config["allocation"]["gpus"]:
        raise RuntimeError("Requires the approved GPU count before RL execution")
    row = None
    if config.get("judge_qualification"):
        gate_file = validate_judge_qualification(config, cli.config.parent)
        if not config.get("dataset_file"):
            raise ValueError("Selected-judge phases require a frozen dataset bundle")
    else:
        input_config, _ = load_configs(cli.config.parent / config["input_config"])
        row = load_input(input_config, training)
        gate_file = Path(config["gate_file"])
        grades = json.loads(gate_file.read_text())
        if grades.get("input_sha256") != input_config["input_sha256"]:
            raise ValueError("Group gate is not tied to the approved private input hash")
        sampling_args = {**training["miles_args"], **config["overrides"]}
        expected_sampling = {
            **sampling_parameters({"miles_args": sampling_args}),
            "skip_special_tokens": sampling_args["rollout_skip_special_tokens"],
        }
        validate_group_gate(
            grades,
            training["miles_args"]["n_samples_per_prompt"],
            expected_sampling=expected_sampling,
            policy=config.get("diagnostic_gate_policy", "complete_only"),
        )
    run_id = U.create_run_id()
    args, conversion_name = resolved_args(config, training, work_dir=cli.work_dir, run_dir=cli.run_dir, run_id=run_id)
    tokenizer = AutoTokenizer.from_pretrained(args["hf_checkpoint"], local_files_only=True)
    rows, service_key = ([row], question_key(row)) if row else ([], None)
    if config.get("dataset_file"):
        rows, service_key = read_bundle(
            Path(config["dataset_file"]),
            expected_sha256=config["dataset_sha256"],
            training=training,
            contract=config.get("dataset_contract"),
            evaluation_only=is_heldout_screen(config),
        )
        (cli.run_dir / "input.json").write_bytes(Path(config["dataset_file"]).read_bytes())
    for item in rows:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["problem"]}],
            tokenize=False,
            add_generation_prompt=True,
            **args["apply_chat_template_kwargs"],
        )
        if formatted != item["formatted_prompt"]:
            raise ValueError("Training prompt differs from the frozen input")
    (cli.run_dir / "input.jsonl").write_text(
        "\n".join(json.dumps(prepare_smoke_row(item), ensure_ascii=False) for item in rows) + "\n"
    )
    (cli.run_dir / "formatted-prompt.txt").write_text(rows[0]["formatted_prompt"])
    (cli.run_dir / "rollout_data").mkdir(exist_ok=True)
    judge_config = (
        json.loads((cli.config.parent / config["judge_config"]).read_text()) if config.get("judge_config") else None
    )
    judge = (
        judge_settings(cli.config.parent / config["judge_config"], judge_config) if judge_config else training["judge"]
    )
    judge_runtime = (
        freeze_judge_setup(cli.run_dir, cli.config.parent / config["judge_config"], judge_config)
        if judge_config
        else {}
    )
    runtime_versions = {"torch": torch.__version__, "rocm": torch.version.hip}
    for package in ("transformers", "ray", "sglang", "megatron-core"):
        try:
            runtime_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            runtime_versions[package] = "source checkout; see container URI and code commit"
    (cli.run_dir / "resolved-config.json").write_text(
        json.dumps(
            {
                "args": args,
                "run_id": run_id,
                "gate_sha256": hashlib.sha256(gate_file.read_bytes()).hexdigest(),
                "question_key": service_key,
                "question_count": len(rows),
                "dataset_sha256": config.get("dataset_sha256"),
                "source_publication_file": config.get("source_publication_file"),
                "judge": {
                    name: judge[name] for name in ("primary_model", "reasoning_effort", "max_completion_tokens")
                },
                "judge_runtime": judge_runtime,
                "runtime_versions": runtime_versions,
                "judge_prompt_sha256": (
                    hashlib.sha256((cli.config.parent / judge_config["prompt_file"]).read_bytes()).hexdigest()
                    if judge_config
                    else None
                ),
            },
            indent=2,
        )
        + "\n"
    )
    wait_for_judge(args["rm_url"], service_key, judge=judge)
    os.environ.update(
        NCCL_NVLS_ENABLE="0",
        RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES="1",
        RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="1",
        # The native TensorBoard adapter otherwise prefixes even absolute paths.
        TENSORBOARD_DIR=str(cli.run_dir / "tensorboard"),
        WANDB_CACHE_DIR=str(cli.work_dir / "cache" / "wandb"),
        WANDB_CONFIG_DIR=str(cli.run_dir / "wandb" / "config"),
        WANDB_DATA_DIR=str(cli.run_dir / "wandb" / "data"),
        TCS_COMPRESS_ARTIFACTS=config.get("artifact_compression", "none"),
    )
    if devices := os.environ.get("HIP_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = devices
    backend = U.ExecuteTrainConfig(output_dir=str(cli.run_dir), run_id=run_id).create_backend()
    conversion_args = {
        key: args[key]
        for key in (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "context_parallel_size",
            "mtp_num_layers",
            "bf16",
            "linear_attention_backend",
            "attention_backend",
        )
    }
    backend.convert_checkpoint(
        model_name=conversion_name,
        megatron_model_type="qwen3.5-4B",
        num_gpus_per_node=args["actor_num_gpus_per_node"],
        dir_dst=str(cli.work_dir / "models"),
        hf_checkpoint=args["hf_checkpoint"],
        extra_args=shlex.join(native_argv(conversion_args)),
    )
    caches = {
        key: os.environ[key]
        for key in (
            "AITER_JIT_DIR",
            "AITER_ROOT_DIR",
            "SGLANG_CACHE_DIR",
            "SGLANG_JIT_CACHE_DIR",
            "FLYDSL_RUNTIME_CACHE_DIR",
            "FLYDSL_AUTOTUNE_CACHE_DIR",
            "MIOPEN_USER_DB_PATH",
            "MIOPEN_CUSTOM_CACHE_DIR",
            "XDG_CACHE_HOME",
            "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "HF_HOME",
            "MILES_HARDWARE_PLATFORM",
            "RAY_TMPDIR",
            "TENSORBOARD_DIR",
            "WANDB_CACHE_DIR",
            "WANDB_CONFIG_DIR",
            "WANDB_DATA_DIR",
            "TCS_COMPRESS_ARTIFACTS",
        )
    }
    try:
        backend.execute_train(
            train_args=shlex.join(native_argv(args)),
            num_gpus_per_node=args["num_gpus_per_node"],
            megatron_model_type="qwen3.5-4B",
            train_script=(
                "experiments/tcs_async_rl/checkpoint_screen.py"
                if config.get("execution") == "checkpoint_screen"
                else "train_async.py"
            ),
            extra_env_vars=caches,
            job_lifetime="launcher",
        )
    finally:
        export_rollouts(cli.run_dir)
    (cli.run_dir / "training-finished.json").write_text(
        json.dumps({"launcher_completed": True, "run_id": run_id}) + "\n"
    )


if __name__ == "__main__":
    main()
