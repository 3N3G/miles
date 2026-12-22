"""Local VM rubric scorer. Reach it through an SSH tunnel, never a public bind."""

import argparse
import asyncio
import hashlib
import json
import statistics
import subprocess
import traceback
from pathlib import Path

from experiments.tcs_async_rl.grade_group import Budget, grade_one
from experiments.tcs_async_rl.group_inference import final_answer
from experiments.tcs_async_rl.judge_client import BEDROCK_VARIABLE, load_credentials
from experiments.tcs_async_rl.judge_comparison import judge_settings
from experiments.tcs_async_rl.reward_hook import REWARD_PROTOCOL_VERSION, question_key
from experiments.tcs_async_rl.rl_inputs import question_set_key


def _service_key(key_file, variable):
    """Validate once at startup. A Bedrock bearer can rotate while the job queues."""
    def read():
        return load_credentials(key_file, variables={variable})[variable]

    initial = read()
    return read if variable == BEDROCK_VARIABLE else initial


class Scorer:
    def __init__(self, *, input_file, directory, config_path, key_file, key=None, budget=None, semaphore=None, archiver=None):
        self.row = json.loads(input_file.read_text())
        self.question_key = question_key(self.row)
        self.config = json.loads(config_path.read_text())
        self.judge = judge_settings(config_path, self.config)
        self.prompt = (config_path.parent / self.config["prompt_file"]).read_text()
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        variable = self.judge["api_key_env"]
        self.key = key if key is not None else _service_key(key_file, variable)
        self.budget = budget if budget is not None else Budget(directory, self.config)
        self.semaphore = semaphore if semaphore is not None else asyncio.Semaphore(self.config["max_concurrency"])
        self.in_flight = {}
        self.archiver = archiver
        manifest = {
            "protocol_version": REWARD_PROTOCOL_VERSION,
            "code_commit": subprocess.check_output(
                ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True
            ).strip(),
            "input_sha256": hashlib.sha256(input_file.read_bytes()).hexdigest(),
            "question_key": self.question_key,
            "judge_config": self.config,
            "judge": self.judge,
            "prompt_sha256": hashlib.sha256(self.prompt.encode()).hexdigest(),
        }
        (directory / "service-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    async def score(self, request):
        if not isinstance(request, dict):
            raise ValueError("Expected a question identity and response text")
        supplied = [name for name in ("final_answer", "response") if name in request]
        if len(supplied) != 1 or not isinstance(request[supplied[0]], str):
            raise ValueError("Expected exactly one final answer or legacy response")
        if request.get("question_key") != self.question_key:
            raise ValueError("Question differs from the approved smoke input")
        truncated = request.get("generator_truncated", False)
        completed = request.get("generator_completed", False)
        if type(truncated) is not bool or type(completed) is not bool or (truncated and completed):
            raise ValueError("Generator finish classification must be Boolean")
        # Protocol 4 also records a normal model stop with an empty final.
        # Transport the extracted answer. Legacy diagnostic
        # clients can still send a delimited response, without changing grading.
        candidate = request["final_answer"] if supplied[0] == "final_answer" else final_answer(request["response"])
        if not candidate:
            if not truncated and not completed:
                raise ValueError("No final answer or recorded model stop/token limit")
            # A normal model stop or length limit can leave the final empty.
            # Send that empty answer to the same rubric judge. Provider failures still raise.
            candidate = ""
        identity = "online-" + hashlib.sha256(candidate.encode()).hexdigest()[:24]
        raw = await self.archiver.before(self.question_key, request) if self.archiver else None
        if identity not in self.in_flight:
            self.in_flight[identity] = asyncio.create_task(self._score(identity, candidate))
        try:
            result = await asyncio.shield(self.in_flight[identity])
            output = {**result, "generator_truncated": truncated,
                      **({"generator_completed": completed} if "generator_completed" in request else {})}
            if self.archiver:
                await self.archiver.after(raw, output, self.directory)
            return output
        except Exception:
            self.in_flight.pop(identity, None)
            raise

    async def _score(self, identity, candidate):
        method = self.config.get("grading_method", "anonymous_pair")
        if method not in ("anonymous_pair", "reference_guided"):
            raise ValueError("Unknown grading method")
        orders = (False, True) if method == "anonymous_pair" else (False,)
        # Resolve only for a new grade. Duplicate deliveries reuse the original task.
        key = self.key() if callable(self.key) else self.key
        grades = await asyncio.gather(
            *(
                grade_one(
                    identity=identity,
                    candidate=candidate,
                    row=self.row,
                    swapped=swapped,
                    judge=self.judge,
                    config=self.config,
                    prompt=self.prompt,
                    key=key,
                    budget=self.budget,
                    semaphore=self.semaphore,
                    directory=self.directory,
                )
                for swapped in orders
            )
        )
        scores = [grade["candidate"]["score"] for grade in grades]
        if not candidate and scores != [0] * len(orders):
            raise ValueError("Empty-final rubric control failed; do not reward an empty answer")
        result = {
            "reward": statistics.mean(scores),
            "scores": scores,
            "identity": identity,
        }
        if method == "anonymous_pair":
            result["judge_order_gap"] = abs(scores[0] - scores[1])
        else:
            # A single reference-guided presentation has no measured order gap.
            result.update(grading_method=method, judge_presentations=1)
        (self.directory / f"{identity}-score.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps({name: value for name, value in result.items() if name != "scores"}),
            flush=True,
        )
        return result


class MultiScorer:
    """Route only pinned questions, sharing one spending cap and concurrency limit."""

    def __init__(self, *, input_file, directory, config_path, key_file, archiver=None):
        bundle = json.loads(input_file.read_text())
        rows = bundle["questions"]
        self.question_key = question_set_key(rows)
        if self.question_key != bundle["question_set_key"]:
            raise ValueError("Reward question collection differs")
        config = json.loads(config_path.read_text())
        self.judge = judge_settings(config_path, config)
        directory.mkdir(parents=True, exist_ok=True)
        variable = self.judge["api_key_env"]
        key = _service_key(key_file, variable)
        budget, semaphore = Budget(directory, config), asyncio.Semaphore(config["max_concurrency"])
        self.scorers = {}
        for row in rows:
            identity = question_key(row)
            folder = directory / identity
            folder.mkdir(exist_ok=True)
            path = folder / "question.json"
            path.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
            self.scorers[identity] = Scorer(
                input_file=path,
                directory=folder,
                config_path=config_path,
                key_file=key_file,
                key=key,
                budget=budget,
                semaphore=semaphore,
                archiver=archiver,
            )
        (directory / "collection-manifest.json").write_text(
            json.dumps(
                {
                    "question_set_key": self.question_key,
                    "questions": sorted(self.scorers),
                    "input_sha256": hashlib.sha256(input_file.read_bytes()).hexdigest(),
                    "shared_usd_cap": config["usd_cap"],
                    "shared_max_concurrency": config["max_concurrency"],
                },
                indent=2,
            )
            + "\n"
        )

    async def score(self, request):
        if not isinstance(request, dict) or request.get("question_key") not in self.scorers:
            raise ValueError("Question is outside the pinned training collection")
        return await self.scorers[request["question_key"]].score(request)


def make_app(scorer):
    # Only the HTTP server needs aiohttp. Pure scorer tests can use stand-in grade calls.
    from aiohttp import web

    pending = set()
    draining = False

    async def health(request):
        return web.json_response(
            {
                "ready": True,
                "protocol_version": REWARD_PROTOCOL_VERSION,
                "question_key": scorer.question_key,
                "model": scorer.judge["primary_model"],
                "reasoning_effort": scorer.judge["reasoning_effort"],
            }
        )

    def failed_response(error, status):
        # Keep structural diagnostics without exception text, credentials,
        # headers, or request bodies.
        print(
            json.dumps(
                {
                    "event": "score_error",
                    "http_status": status,
                    "error_type": type(error).__name__,
                    "frames": [
                        {"file": frame.filename, "line": frame.lineno, "function": frame.name}
                        for frame in traceback.extract_tb(error.__traceback__)
                    ],
                }
            ),
            flush=True,
        )
        return web.json_response({"error_type": type(error).__name__}, status=status)

    async def score(request):
        if draining:
            raise web.HTTPServiceUnavailable()
        task = asyncio.current_task()
        pending.add(task)
        try:
            return web.json_response(await scorer.score(await request.json()))
        except web.HTTPException as error:
            return failed_response(error, error.status)
        except ValueError as error:
            return failed_response(error, 422)
        except Exception as error:
            return failed_response(error, 502)
        finally:
            pending.discard(task)

    async def drain(request):
        nonlocal draining
        draining = True
        if pending:
            await asyncio.gather(*(asyncio.shield(task) for task in tuple(pending)))
        return web.json_response({"drained": True, "pending": len(pending)})

    app = web.Application(client_max_size=32 * 1024**2)
    app.router.add_get("/health", health)
    app.router.add_post("/score", score)
    app.router.add_post("/drain", drain)
    return app


def main():
    from aiohttp import web

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("judge_group_v1.json"))
    parser.add_argument("--key-file", type=Path, default=Path.home() / ".config/api-keys.env")
    parser.add_argument("--port", type=int, default=18491)
    parser.add_argument("--gcs-run-id")
    args = parser.parse_args()
    from experiments.tcs_async_rl.gcs_run_archive import AnswerArchive

    archiver = AnswerArchive(args.directory.parent / "gcs-stages", args.gcs_run_id) if args.gcs_run_id else None
    cls = MultiScorer if "questions" in json.loads(args.input_file.read_text()) else Scorer
    scorer = cls(input_file=args.input_file, directory=args.directory, config_path=args.config,
                 key_file=args.key_file, archiver=archiver)
    web.run_app(make_app(scorer), host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    main()
