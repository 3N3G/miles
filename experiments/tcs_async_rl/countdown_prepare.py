"""Generate fresh Countdown train/development data while protecting supplied evals."""

import argparse
import collections
import hashlib
import json
import random
import time
from pathlib import Path

from experiments.tcs_async_rl.countdown_math import band_of, candidates, divisor_bucket, is_prime
from experiments.tcs_async_rl.gsm8k_artifacts import write_json


def task_key(row):
    return tuple(sorted(row["numbers"])), int(row["target"])


def stratum(row):
    target = int(row["target"])
    return len(str(target)), str(target)[0], is_prime(target), divisor_bucket(target)


def choose(pool, *, per_band, impossible, seed):
    rng = random.Random(seed)
    bands = collections.defaultdict(list)
    for row in pool:
        bands[row["band"]].append(row)
    selected = []
    for band in ("b0_easy", "b1_4-7", "b2_2-3", "b3_1"):
        if len(bands[band]) < per_band:
            raise ValueError(f"Insufficient fresh {band}: {len(bands[band])} < {per_band}")
        selected.extend(rng.sample(bands[band], per_band))
    hard = [row for row in selected if row["band"] != "b0_easy"]
    desired = collections.Counter(stratum(row) for row in rng.choices(hard, k=impossible))
    available = collections.defaultdict(list)
    for row in bands["impossible"]:
        available[stratum(row)].append(row)
    extra = []
    for key, count in desired.items():
        if len(available[key]) < count:
            raise ValueError(f"Insufficient matched impossible stratum {key}: {len(available[key])} < {count}")
        extra.extend(rng.sample(available[key], count))
    rng.shuffle(selected)
    rng.shuffle(extra)
    return selected, extra


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def prepare(eval_dir, output, *, candidate_source=None):
    output.mkdir(parents=True, exist_ok=False)
    protected, provenance = set(), {}
    for path in sorted(eval_dir.glob("tasks_cd*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        protected.update(task_key(row) for row in rows)
        provenance[path.name] = {"rows": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        # Keep protected evaluation bytes separate from training and development.
        (output / "protected-eval").mkdir(exist_ok=True)
        (output / "protected-eval" / path.name).write_bytes(path.read_bytes())
    if len(protected) != 146 or len(provenance) != 5:
        raise ValueError("Protected evaluation inventory differs from the inspected source")
    seen = set(protected)
    started = time.monotonic()
    counts = {}
    for split, draws, seeds, per_band, impossible in (
        ("train", (45000, 5000), (100, 104), 600, 800),
        ("development", (9000, 1000), (101, 105), 96, 128),
    ):
        pool = []
        original = candidate_source / f"{split}-candidates.jsonl" if candidate_source else None
        if original is not None and original.exists():
            pool = [json.loads(line) for line in original.read_text().splitlines()]
            for row in pool:
                if task_key(row) in seen:
                    raise ValueError("Resumed candidate pool overlaps protected or prior-split rows")
                seen.add(task_key(row))
        initial = [] if pool else list(zip(seeds, draws, ((1000, 9999), (10000, 99999)), strict=True))
        for seed, n, limits in initial:
            for index, (numbers, target, subsets) in enumerate(candidates(seed, n, *limits)):
                row = {"id": f"cd_fresh_{seed}_{index}", "kind": "countdown", "target": str(target),
                       "n": 4, "numbers": numbers, "band": band_of(subsets), "subsets": subsets}
                key = task_key(row)
                if key in seen:
                    continue
                seen.add(key)
                pool.append(row)
                if index % 5000 == 0:
                    print(json.dumps({"split": split, "seed": seed, "draw": index,
                                      "seconds": round(time.monotonic() - started, 1)}), flush=True)
        extensions = []
        for attempt in range(5):
            try:
                solvable, extra = choose(pool, per_band=per_band, impossible=impossible, seed=seeds[0])
                break
            except ValueError:
                if attempt == 4:
                    raise
                seed = (108 if split == "train" else 109) + 4 * attempt
                print(json.dumps({"matching_extension": split, "seed": seed, "draws": 10000}), flush=True)
                extensions.append({"seed": seed, "draws": 10000})
                for index, (numbers, target, subsets) in enumerate(candidates(seed, 10000)):
                    row = {"id": f"cd_fresh_{seed}_{index}", "kind": "countdown", "target": str(target),
                           "n": 4, "numbers": numbers, "band": band_of(subsets), "subsets": subsets}
                    if task_key(row) not in seen:
                        seen.add(task_key(row))
                        pool.append(row)
        write_jsonl(output / f"{split}-candidates.jsonl", pool)
        write_jsonl(output / f"{split}-solvable.jsonl", solvable)
        mixed = [*solvable, *extra]
        random.Random(seeds[0]).shuffle(mixed)
        write_jsonl(output / f"{split}-mixed.jsonl", mixed)
        counts[split] = {"candidate_bands": dict(collections.Counter(row["band"] for row in pool)),
                         "solvable": len(solvable), "impossible": len(extra), "seeds": seeds,
                         "draws": draws, "matching_extensions": extensions}
        print(json.dumps({"split_complete": split, **counts[split]}), flush=True)
    write_json(output / "preparation.json", {
        "source_commit": "8beebde6150f607d2dd4bfd4a97db6435bc6cf61",
        "verifier_sha256": hashlib.sha256(Path(__file__).with_name("countdown_math.py").read_bytes()).hexdigest(),
        "protected_eval": provenance, "protected_unique_pairs": len(protected), "splits": counts,
        "elapsed_seconds": time.monotonic() - started, "candidate_source": str(candidate_source) if candidate_source else None,
        "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in output.glob("*.jsonl")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-source", type=Path)
    cli = parser.parse_args()
    prepare(cli.eval_dir, cli.output, candidate_source=cli.candidate_source)
