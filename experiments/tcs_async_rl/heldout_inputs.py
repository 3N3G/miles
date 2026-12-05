"""Freeze the user-requested complete TCSBench2026 evaluation without score-based selection."""

import argparse
import collections
import hashlib
import json
from pathlib import Path

from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rl_inputs import question_set_key
from experiments.tcs_async_rl.rubric_judge import rubric_items

DATASET = "ian-and-friends/TCSBench_2026_eval"
REVISION = "7e457d1f7ecdba6f840e2b7171d15e229410142e"
PARQUET_SHA256 = "0e3e22824e2ee20a2cc134a58afbac3c369fe7d911006887f40f99d5bc9c4c89"


def freeze_rows(source, *, tokenizer, training_rows):
    if len(source) != 120 or len({row["problem_id"] for row in source}) != 120:
        raise ValueError("Expected all120 unique source problems")
    strata = collections.Counter((row["conf"], row["prompt_type"]) for row in source)
    expected = {(conf, kind): 30 for conf in ("FOCS_2026", "STOC_2026")
                for kind in ("proof_writing", "proof_strategy")}
    if strata != expected:
        raise ValueError("Evaluation conference/category composition differs")
    training_keys = {question_key(row) for row in training_rows}
    training_papers = {row["paper_id"] for row in training_rows}
    rows = []
    for index, original in enumerate(source):
        # Selection-screen scores never reach either the actor or the judge.
        row = {key: original[key] for key in (
            "problem_id", "paper_id", "node_id", "problem", "answer", "rubric",
            "difficulty", "prompt_type", "target_level", "title", "topic_tags",
        )}
        row.update(cohort=original["conf"], row=index)
        if question_key(row) in training_keys or row["paper_id"] in training_papers:
            raise ValueError("Held-out evaluation overlaps the actual training corpus")
        rubric_items(row["rubric"])
        row["formatted_prompt"] = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["problem"]}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True,
        )
        row["prompt_tokens"] = len(tokenizer.encode(row["formatted_prompt"], add_special_tokens=False))
        if row["prompt_tokens"] + 90000 > 98304:
            raise ValueError("A held-out prompt cannot fit the frozen90k output budget")
        rows.append(row)
    return {"dataset_repo_id": DATASET, "dataset_revision": REVISION,
            "question_set_key": question_set_key(rows), "questions": rows}


def prepare(parquet, tokenizer_dir, training_bundle, output):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    if hashlib.sha256(parquet.read_bytes()).hexdigest() != PARQUET_SHA256:
        raise ValueError("Held-out source differs from its pinned revision")
    columns = ["problem_id", "paper_id", "node_id", "problem", "answer", "rubric", "difficulty",
               "prompt_type", "target_level", "title", "topic_tags", "conf"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    bundle = freeze_rows(pq.read_table(parquet, columns=columns).to_pylist(), tokenizer=tokenizer,
                         training_rows=json.loads(training_bundle.read_text())["questions"])
    output.mkdir(parents=True, exist_ok=True)
    path = output / "heldout-120-bundle-v1.json"
    path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n")
    report = {"dataset_repo_id": DATASET, "dataset_revision": REVISION, "parquet_sha256": PARQUET_SHA256,
              "bundle_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "question_set_key": bundle["question_set_key"], "questions": len(bundle["questions"]),
              "max_prompt_tokens": max(row["prompt_tokens"] for row in bundle["questions"]),
              "difficulty_counts": dict(collections.Counter(row["difficulty"] for row in bundle["questions"])),
              "training_question_overlap": 0, "training_paper_overlap": 0,
              "selection_screen_scores_used": False, "heldout_reads": 120,
              "model_generations": 0, "optimizer_updates": 0}
    (output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parquet", "tokenizer-dir", "training-bundle", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
