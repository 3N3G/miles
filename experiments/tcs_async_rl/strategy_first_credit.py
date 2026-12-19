"""Describe zero-to-positive transitions on the two completed strategy screens.

Supply the restored result directories under their original names. Optionally
reuse the answer tables produced by audit_rows when the archives were local.
Never resample, regrade, change the primary analysis or merge the two panels.
"""

import argparse
import collections
from pathlib import Path

from experiments.tcs_async_rl.strategy_comparison import AFTER, BEFORE, EVIDENCE, audit_rows, read, write_once


def threshold(groups, minimum, repeats):
    cells = collections.Counter()
    for pair in groups:
        flags = tuple(sum(score >= minimum for score in scores) >= repeats for scores in pair)
        cells[flags] += 1
    return dict(
        minimum=minimum,
        repeats=repeats,
        original=cells[True, False] + cells[True, True],
        trained=cells[False, True] + cells[True, True],
        lost=cells[True, False],
        gained=cells[False, True],
        neither=cells[False, False],
    )


def describe(keys, published, before, after, focus):
    groups = []
    changed = []
    for key in keys:
        values = published[key]
        pair = [before[key], after[key]]
        scores = [[row["score"] for row in side] for side in pair]
        if any(len(s) != 8 or sum(s) != 8 * values[k] for s, k in zip(scores, ("original", "trained"), strict=True)):
            raise ValueError("Incomplete group or disagreement with the published result")
        groups.append(scores)
        if any(scores[0]) == any(scores[1]):
            continue
        positive = [row for side in pair for row in side if row["score"]]
        changed.append(
            dict(
                question_key=key,
                paper=values["paper"],
                optimizer_visits=values["optimizer_visits"],
                scores=scores,
                capped=[sum(r["capped"] for r in side) for side in pair],
                empty=[sum(not r["final_chars"] for r in side) for side in pair],
                central_item=focus.get(key, {}).get("index"),
                credited=[{k: row.get(k) for k in ("index", "score", "earned", "central_points")} for row in positive],
            )
        )
    return dict(
        questions=len(keys),
        thresholds=[threshold(groups, m, n) for m, n in ((1, 1), (1, 2), (2, 1), (3, 1), (5, 1))],
        net_points_from_transitions=sum(sum(t) - sum(b) for b, t in groups if any(b) != any(t)),
        all_net_points=sum(sum(t) - sum(b) for b, t in groups),
        transitions=changed,
    )


def build(runs, work, reuse_tables=False):
    panel = read(EVIDENCE / "strategy_panels_20261213.json")
    comparison = read(EVIDENCE / "strategy_comparison_20261219.json")
    keys = panel["keys"]["validation"] + panel["keys"]["fit"]
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    groups = []
    for name, side in ((BEFORE, "original"), (AFTER, "trained")):
        run = runs / name
        if read(run / "screen-complete.json")["responses_sha256"] != comparison[side + "_responses_sha256"]:
            raise ValueError("Source differs from the published comparison")
        table = read(work / f"{name}.json") if reuse_tables else audit_rows(run, panel, work, set())
        summary = read(run / "screen-summary.json")["questions"]
        for index, (key, native) in enumerate(zip(keys, summary, strict=True)):
            rows = table[key]
            if (
                native["question_key"] != key
                or [r["index"] for r in rows] != list(range(index * 8, index * 8 + 8))
                or collections.Counter(r["score"] for r in rows) != {float(k): v for k, v in native["reward_counts"].items()}
                or any(sum(r["earned"].values()) != r["score"] for r in rows)
            ):
                raise ValueError("Native and audited answers disagree")
        groups.append(table)
    result = {"scope": "Post hoc, score-visible. Order is original then iteration 14. No score changes."}
    for name in ("validation", "fit"):
        result[name] = describe(
            panel["keys"][name], comparison[name]["by_question"], *groups, panel["validation_central_item"]
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--reuse-tables", action="store_true")
    args = parser.parse_args()
    write_once(EVIDENCE / "strategy_first_credit_20261219.json", build(args.runs, args.work, args.reuse_tables))
