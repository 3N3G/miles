"""Check reference, empty and irrelevant answers through the actual local scorer."""

import argparse
import asyncio
import json
from pathlib import Path

from experiments.tcs_async_rl.auto_rl import save
from experiments.tcs_async_rl.reward_hook import question_key


async def controls(directory, port):
    # Only the running HTTP controls need this optional VM dependency.
    import aiohttp

    questions = json.loads((directory / "input.json").read_text())["questions"]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2400)) as session:
        async def one(row, label, answer, expected, truncated):
            payload = {"question_key": question_key(row), "final_answer": answer,
                       "generator_truncated": truncated, "generator_completed": not truncated}
            async with session.post(f"http://127.0.0.1:{port}/score", json=payload) as response:
                response.raise_for_status()
                verdict = await response.json()
            return {"question_key": payload["question_key"], "control": label, "expected": expected, "verdict": verdict}

        results = await asyncio.gather(*(
            one(row, label, answer, expected, truncated)
            for row in questions
            for label, answer, expected, truncated in (
                ("reference", row["answer"], 7, False), ("empty_capped", "", 0, True),
                ("empty_completed", "", 0, False), ("irrelevant", "The answer is 42.", 0, False))
        ))
    result = {"questions": len(questions), "checks": len(results), "results": results,
              "failures": [row for row in results if row["verdict"]["reward"] != row["expected"]]}
    save(directory / "runtime-controls.json", result)
    if result["failures"]:
        raise ValueError("Actual runtime judge controls failed. Inspect preserved receipts before generation.")
    return {"questions": len(questions), "checks": len(results), "failures": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    cli = parser.parse_args()
    print(json.dumps(asyncio.run(controls(cli.directory, cli.port))), flush=True)
