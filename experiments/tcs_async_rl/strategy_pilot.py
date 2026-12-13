"""Rebuild the approved strategy inputs using only training-eligible bundles and historical scores."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from experiments.tcs_async_rl import strategy_efficiency as selector
from experiments.tcs_async_rl.rl_inputs import question_set_key
from experiments.tcs_async_rl.rubric_judge import rubric_items

HERE = Path(__file__).parent
FIT_SEED = 20261214
SCREEN_SEED = 20261213


def write_once(path, data):
    encoded = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError(f"Refusing a changed frozen artifact at {path}")
    else:
        with path.open("xb") as output:
            output.write(encoded)
    return hashlib.sha256(encoded).hexdigest()


def select(runs):
    source = runs / selector.SOURCE
    questions = selector.load_questions(runs, selector.SOURCE)
    prior = selector.load_questions(runs, "easy-medium-group8-v3")
    trace = source / "review-05/all-completed.json"
    if hashlib.sha256(trace.read_bytes()).hexdigest() != selector.GENERATION_SHA:
        raise ValueError("Score history differs from the audited run")
    rows = json.loads(trace.read_text())["rows"]
    observed = {row["question_key"] for row in rows}
    prior_papers = {q["paper_id"] for q in prior.values()}
    splits, _ = selector.preview(questions, prior_papers, observed, selector.visits(rows, {}, questions))
    audit = json.loads((HERE / "evidence/strategy_efficiency_20261213.json").read_text())
    for name, keys in splits.items():
        if question_set_key([questions[k] for k in keys]) != audit["preview_only"]["splits"][name]["question_set_key"]:
            raise ValueError(f"{name} does not match the pilot proposal")
    train = splits["history"] + splits["fresh"]
    validation = splits["validation"]
    papers = {questions[k]["paper_id"] for k in validation}
    excluded = prior_papers | {questions[k]["paper_id"] for k in observed.union(train)}
    if len(papers) != 64 or papers & excluded or len(set(train)) != 174:
        raise ValueError("Invalid paper holdout or training pool")
    fit = random.Random(FIT_SEED).sample(sorted(k for k in train if questions[k]["difficulty"] == "hard"), 16)
    return questions, {**splits, "fit": fit}


def headings(row):
    titles = {
        int(i): title.strip()
        for i, title in re.findall(r"(?m)^\s*(\d+)\.\s*\[[0-9.]+\s*pts?\][ \t]*(.*)$", row["rubric"])
    }
    if list(titles) != [i for i, _ in rubric_items(row["rubric"])]:
        raise ValueError("Rubric headings differ from scored items")
    return titles


def prepare(runs, output):
    questions, splits = select(runs)
    output.mkdir(exist_ok=True, parents=True)
    revision = json.loads((runs / selector.SOURCE / "input.json").read_text())["dataset_revision"]
    manifest = {"keys": splits, "fit_seed": FIT_SEED, "screen_seed": SCREEN_SEED, "bundles": {}}
    for name, keys in (
        ("train", splits["history"] + splits["fresh"]),
        ("screen", splits["validation"] + splits["fit"]),
    ):
        rows = [questions[k] for k in keys]
        identity = question_set_key(rows)
        data = {"dataset_revision": revision, "question_set_key": identity, "questions": rows}
        digest = write_once(output / f"strategy-{name}-v1.json", data)
        manifest["bundles"][name] = {"question_set_key": identity, "sha256": digest, "count": len(keys)}
    controls = random.Random(SCREEN_SEED)
    manifest["screen_controls"] = controls.sample(sorted(splits["validation"]), 2) + controls.sample(
        sorted(splits["fit"]), 2
    )
    manifest["blind_pairs"] = random.Random(SCREEN_SEED).sample(sorted(splits["validation"]), 16)
    write_once(output / "manifest.json", manifest)
    return questions, splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    cli = parser.parse_args()
    questions, splits = prepare(cli.runs, cli.output)
    for i, key in enumerate(splits["validation"]):
        print(i, " | ".join(f"{n} {text[:46]}" for n, text in headings(questions[key]).items()))
