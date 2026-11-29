"""Prepare a smaller-target curriculum with exact exclusion and a frozen prompt scaffold."""

import argparse
import collections
import copy
import json
import random
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl.countdown_math import band_of, candidates, evaluate, solve
from experiments.tcs_async_rl.countdown_prepare import task_key, write_jsonl
from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.rl_artifacts import file_sha256


def format_from_scaffold(task, scaffold, *, split):
    row = copy.deepcopy(scaffold)
    prefix = row["messages"][-1]["content"].rsplit("\nNumbers:", 1)[0]
    row["messages"][-1]["content"] = prefix + f"\nNumbers: {task['numbers']}\nTarget: {task['target']}"
    row["label"] = str(task["target"])
    row["metadata"].update(source_row=task["id"], control_split=split, countdown_task=task)
    return row


def prepare(source, scaffold_run, output):
    output.mkdir(parents=True, exist_ok=False)
    protected, seen, provenance = set(), set(), {}
    for path in sorted((source / "protected-eval").glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        protected.update(task_key(row) for row in rows)
        provenance[path.name] = {"rows": len(rows), "sha256": file_sha256(path)}
    if len(protected) != 146 or len(provenance) != 5:
        raise ValueError("Protected evaluation inventory changed")
    seen.update(protected)
    for name in ("train-candidates.jsonl", "development-candidates.jsonl"):
        with (source / name).open() as stream:
            seen.update(task_key(json.loads(line)) for line in stream)
    prior_count = len(seen)
    with (scaffold_run / "train.jsonl").open() as stream:
        scaffold = json.loads(next(stream))
    old_content = scaffold["messages"][-1]["content"]
    old_formatted = (scaffold_run / "expected-prompt.txt").read_text()
    if old_formatted.count(old_content) != 1 or scaffold["metadata"]["allow_give_up"]:
        raise ValueError("Require the frozen check-only source scaffold")
    started, counts, selected_keys = time.monotonic(), {}, set()
    for split, seed, draws, count in (("train", 112, 2000, 1024), ("development", 113, 500, 128)):
        pool = []
        for index, (numbers, target, subsets) in enumerate(candidates(seed, draws, 100, 299)):
            row = {"id": f"cd_curriculum_{seed}_{index}", "kind": "countdown", "target": str(target),
                   "n": 4, "numbers": numbers, "subsets": subsets, "band": band_of(subsets)}
            key = task_key(row)
            if key not in seen:
                seen.add(key)
                pool.append(row)
            if index % 500 == 0:
                print(json.dumps({"split": split, "draw": index, "seconds": time.monotonic()-started}), flush=True)
        solvable = [row for row in pool if row["subsets"] > 0]
        chosen = random.Random(seed).sample(solvable, count)
        keys = {task_key(row) for row in chosen}
        if len(keys) != count or keys & selected_keys or keys & protected:
            raise ValueError("Curriculum has overlapping or duplicate selected pairs")
        selected_keys.update(keys)
        write_jsonl(output / f"{split}-candidates.jsonl", pool)
        write_jsonl(output / f"{split}-solvable.jsonl", chosen)
        formatted = [format_from_scaffold(row, scaffold, split=split) for row in chosen]
        write_jsonl(output / ("train.jsonl" if split == "train" else "validation.jsonl"), formatted)
        if split == "train":
            expected = old_formatted.replace(old_content, formatted[0]["messages"][-1]["content"])
            (output / "expected-prompt.txt").write_text(expected)
            witness = solve(chosen[0]["numbers"], int(chosen[0]["target"]))
            if evaluate(witness, chosen[0]["numbers"])[:2] != (int(chosen[0]["target"]), None):
                raise ValueError("Independent exact witness failed")
            write_json(output / "preparation-example.json", {"task": chosen[0], "witness": witness,
                       "formatted_input": expected, "witness_in_model_input": False})
        counts[split] = {"seed": seed, "draws": draws, "selected": count,
                         "candidate_bands": dict(collections.Counter(row["band"] for row in pool)),
                         "selected_bands": dict(collections.Counter(row["band"] for row in chosen))}
    write_json(output / "preparation.json", {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "generator_sha256": file_sha256(Path(__file__).with_name("countdown_math.py")),
        "target_range_inclusive": [100, 299], "protected_eval": provenance,
        "excluded_prior_unique_pairs": prior_count, "protected_unique_pairs": len(protected),
        "splits": counts, "elapsed_seconds": time.monotonic()-started,
        "scaffold_run": scaffold_run.name, "scaffold_input_sha256": file_sha256(scaffold_run / "train.jsonl"),
        "scaffold_prompt_sha256": file_sha256(scaffold_run / "expected-prompt.txt"),
        "prompt_protocol": scaffold["metadata"]["prompt_protocol"],
        "files": {p.name: file_sha256(p) for p in output.glob("*.jsonl")},
    })
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--scaffold-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.scaffold_run, args.output)
