"""Freeze an exploration trial's config and inputs before Slurm submission."""

import argparse
import copy
import json
import os
import random
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.countdown_env import DEMONSTRATION_PATH, MAX_CALLS, PROMPT_PROTOCOL, REWARD_SETTINGS, format_input
from experiments.tcs_async_rl.countdown_rollout import MAX_TURN_TOKENS
from experiments.tcs_async_rl.gsm8k_control import render_job
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256

CONFIG_ROOT = Path(__file__).parent


def render_prompt(row, tokenizer_config):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.filters["tojson"] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)
    return environment.from_string(tokenizer_config["chat_template"]).render(
        messages=row["messages"], tools=row.get("tools"), add_generation_prompt=True)


def stage(cli):
    config_path = CONFIG_ROOT / f"{cli.name}.json"
    if config_path.exists() or cli.run_dir.exists():
        raise ValueError("Trials are immutable. Choose a new name.")
    config = copy.deepcopy(json.loads((CONFIG_ROOT / "toy_gsm8k_qualification_20261129.json").read_text()))
    config.update(benchmark=cli.benchmark, trial=cli.name, seed=cli.seed)
    config["allocation"]["partition"] = cli.partition
    config["shared"].update(maximum_optimizer_updates=cli.updates, seeds=[cli.seed],
                            rollout_seed=cli.seed, eval_interval=cli.eval_interval, lr=cli.lr)
    config["runtime_overrides"]["save_interval"] = cli.eval_interval
    cli.run_dir.mkdir(parents=True)
    source = cli.data_dir
    if cli.benchmark == "gsm8k":
        for name in ("train.jsonl", "validation.jsonl", "expected-prompt.txt"):
            os.link(source / name, cli.run_dir / name)
    else:
        condition = cli.condition
        mixed = condition != "solvable"
        allow = condition == "mixed-giveup"
        config["condition"] = condition
        config["generation_limits"] = {"max_tool_calls": MAX_CALLS, "max_output_tokens_per_turn": MAX_TURN_TOKENS,
                                       "trajectory_budget_counts_tool_observations": True}
        config["data"] = {"kind": "fresh_countdown", "preparation_sha256": file_sha256(source / "preparation.json"),
                          "protected_eval_used_for_training": False, "condition": condition,
                          "prompt_protocol": PROMPT_PROTOCOL,
                          "demonstration_sha256": file_sha256(DEMONSTRATION_PATH)}
        config["partitions"] = {"development_source": "fresh seeds101/105", "supplied_eval_uses_before_selection": 0}
        config["reward_definition"] = (
            "Exact four-number positive-integer arithmetic verifier. " + json.dumps(REWARD_SETTINGS, sort_keys=True)
            + ". Primary accuracy is solvable solve rate.")
        config["reward"] = REWARD_SETTINGS
        config["shared"].update(rollout_max_response_len=4096, eval_max_response_len=4096)
        config["runtime_overrides"].update(
            tool_key="tools", reward_key="reward", seq_length=8192, sglang_context_length=8192,
            rollout_max_context_len=8192,
            custom_generate_function_path="experiments.tcs_async_rl.countdown_rollout.generate",
            custom_rollout_log_function_path="experiments.tcs_async_rl.countdown_artifacts.log_training")
        for split, target in (("train", "train"), ("development", "validation")):
            rows = [json.loads(line) for line in (source / f"{split}-{'mixed' if mixed else 'solvable'}.jsonl").read_text().splitlines()]
            if split == "development" and cli.screen:
                # A fixed fresh screen reduces first-launch cost without using supplied eval sets.
                by_band = {}
                for row in rows:
                    by_band.setdefault(row["band"], []).append(row)
                rows = [row for band in sorted(by_band) for row in
                        random.Random(20261129).sample(by_band[band], 8)]
            formatted = [format_input(row, allow_give_up=allow, split=split) for row in rows]
            (cli.run_dir / f"{target}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in formatted))
        example = json.loads(next((cli.run_dir / "train.jsonl").open()))
        tokenizer = json.loads(cli.tokenizer_config.read_text())
        (cli.run_dir / "expected-prompt.txt").write_text(render_prompt(example, tokenizer))
        write_json(cli.run_dir / "countdown-preparation.json", json.loads((source / "preparation.json").read_text()))
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    (cli.run_dir / "approved-config.json").write_bytes(config_path.read_bytes())
    write_json(cli.run_dir / "input-provenance.json", {
        "source_directory": str(source), "files": {name: file_sha256(cli.run_dir / name)
        for name in ("train.jsonl", "validation.jsonl", "expected-prompt.txt")},
        "screen": cli.screen, "config_file": str(config_path.relative_to(CONFIG_ROOT.parents[1]))})
    print(str(config_path))


def finalize(cli):
    config_path = CONFIG_ROOT / f"{cli.name}.json"
    config = json.loads(config_path.read_text())
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Commit all trial code and configuration before finalizing")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    checkout = cli.work_dir / "checkouts" / cli.name
    remote = cli.work_dir / "runs" / cli.name
    write_json(cli.run_dir / "submission.json", {
        "arm": cli.arm, "source_commit": commit, "checkout": str(checkout), "remote_run": str(remote),
        "work_dir": str(cli.work_dir), "walltime_seconds": cli.seconds,
        "session_uuid": "01a1ed24-1032-7731-910b-824f484f5f71", "trial": cli.name,
    })
    relative = config_path.relative_to(CONFIG_ROOT.parents[1])
    script = render_job(repo=checkout, work_dir=cli.work_dir, run_dir=remote, config=config,
                        config_path=checkout / relative, arm=cli.arm,
                        expected_commit=commit, seconds=cli.seconds, cpus_per_task=16)
    (cli.run_dir / "job.py").write_text(script)
    print(json.dumps({"checkout": str(checkout), "remote_run": str(remote), "commit": commit}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage", "finalize"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("gsm8k", "countdown"), default="gsm8k")
    parser.add_argument("--partition", choices=("mi3501x", "mi3001x"), default="mi3501x")
    parser.add_argument("--condition", choices=("solvable", "mixed", "mixed-giveup"), default="solvable")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--tokenizer-config", type=Path)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--arm", choices=("reference", "cispo"), default="reference")
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--work-dir", type=Path, default=Path('/work1/aviralkumar/geney/tcs-async-rl'))
    cli = parser.parse_args()
    (stage if cli.phase == "stage" else finalize)(cli)
