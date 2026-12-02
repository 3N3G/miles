"""Replay the one failed payload on the transferred ledger, with at most one paid call.

Run from the VM repository with --execute only after parent-closure.json exists.
Without that flag, validate the exact cached request and print its fingerprint.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.auto_rl import start_service
from experiments.tcs_async_rl.diagnose_rl import completed_judge_receipt
from experiments.tcs_async_rl.grade_group import Budget, reserve_cost, usage_cost
from experiments.tcs_async_rl.judge_client import load_credentials, request_chat
from experiments.tcs_async_rl.judge_comparison import judge_settings
from experiments.tcs_async_rl.reward_hook import question_key, validate_reward
from experiments.tcs_async_rl.rl_artifacts import _atomic_bytes
from experiments.tcs_async_rl.rubric_judge import messages, parse_grade, rubric_items

RUN = Path.home() / ".cache/miles/tcs-async-rl/runs/cap-penalty-236-v2"
QUESTION = "ebc4e9e3ff16a2c07cdb278307bc0a39b0b06db8b57ca4e3808506f2680b0634"
IDENTITY = "online-ce1ee601a69b5670934af8c1"
FINGERPRINT_PREFIX = "828c630263ab"
CONFIG = Path(__file__).resolve().parents[1] / "judge_reference_v5_20261125.json"


def save(path, value):
    _atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def main():
    closure = json.loads((RUN / "parent-closure.json").read_text())
    assert closure["helpers_closed"] and closure["archive_verified"]
    folder = RUN / "judging" / QUESTION
    original = folder / f"{IDENTITY}-order0-{FINGERPRINT_PREFIX}-attempt0.json"
    original_bytes = original.read_bytes()
    failed = json.loads(original_bytes)
    assert failed["http_status"] == 400 and failed["attempt"] == 0
    payload = failed["payload"]
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    assert fingerprint == failed["request_sha256"] and fingerprint.startswith(FINGERPRINT_PREFIX)
    row = next(q for q in json.loads((RUN / "input.json").read_text())["questions"] if question_key(q) == QUESTION)
    content = json.loads(payload["messages"][1]["content"])
    config_path = CONFIG
    config = json.loads(config_path.read_text())
    judge = judge_settings(config_path, config)
    assert (payload["model"], payload["reasoning_effort"]) == (
        judge["primary_model"], judge["reasoning_effort"]
    )
    prompt = (config_path.parent / config["prompt_file"]).read_text()
    assert payload["messages"] == messages(
        row, content["candidate_solution"], swapped=False, system_prompt=prompt,
        grading_method=config["grading_method"], clarify_items="output_contract" in content,
    )
    ledger = RUN / "judging/budget.jsonl"
    inherited = ledger.read_bytes()[:closure["ledger_bytes"]]
    assert hashlib.sha256(inherited).hexdigest() == closure["ledger_sha256"]
    budget = Budget(RUN / "judging", config)
    result = {"request_sha256": fingerprint, "maximum_new_paid_calls": 1, "budget_before": budget.total}
    if "--execute" not in sys.argv:
        print(json.dumps(result))
        return
    attempt = folder / f"{IDENTITY}-order0-{FINGERPRINT_PREFIX}-attempt1.json"
    canonical = folder / f"{IDENTITY}-order0-{FINGERPRINT_PREFIX}.json"
    if canonical.exists() or attempt.exists():
        receipt = json.loads((canonical if canonical.exists() else attempt).read_text())
        result["new_paid_calls"] = 0
    else:
        call_id = f"{IDENTITY}-0-{FINGERPRINT_PREFIX}-1"
        assert all(json.loads(line)["call_id"] != call_id for line in ledger.read_text().splitlines()), (
            "A previous diagnostic reservation has no receipt. Do not send another request."
        )
        reserved = reserve_cost(payload, config)
        key = load_credentials(Path.home() / ".config/api-keys.env")[judge["api_key_env"]]
        budget.reserve(reserved, call_id)
        receipt = request_chat(payload, key=key, endpoint=config["endpoint"], timeout=config["timeout_seconds"])
        receipt.update(identity=IDENTITY, swapped=False, request_sha256=fingerprint, attempt=1, payload=payload)
        usage = receipt.get("body", {}).get("usage")
        if usage is not None:
            budget.settle(reserved, usage_cost(usage, config), call_id)
        save(attempt, receipt)
        result["new_paid_calls"] = 1
    assert receipt["payload"] == payload and original.read_bytes() == original_bytes
    result.update(http_status=receipt.get("http_status"), provider_error=receipt.get("provider_error"),
                  budget_after=Budget(RUN / "judging", config).total)
    if receipt.get("http_status") == 200:
        choice = receipt["body"]["choices"][0]
        result["finish_reason"] = choice["finish_reason"]
        if choice["finish_reason"] == "stop":
            grade = parse_grade(choice["message"]["content"], rubric_items(row["rubric"]), answer_labels=("candidate",))
            result["valid_grade"] = True
            result["score"] = grade["candidate"]["score"]
            save(canonical, receipt)
    save(RUN / "exact-http400-replay.json", result)
    print(json.dumps(result))


def finish_via_service():
    """Exercise the real scorer and its existing bounded length-retry policy."""
    config_path = CONFIG.parent / "rl_cap_penalty_236_v2.json"
    config, training = load_configs(config_path)
    assert config == json.loads((RUN / "approved-config.json").read_text())
    port = urlsplit(config["overrides"]["rm_url"]).port
    folder = RUN / "judging" / QUESTION
    original = json.loads((folder / f"{IDENTITY}-order0-{FINGERPRINT_PREFIX}-attempt0.json").read_text())
    content = json.loads(original["payload"]["messages"][1]["content"])
    service, _ = start_service(
        input_file=RUN / "input.json", directory=RUN, port=port, training=training,
        python=Path.home() / ".cache/miles/tcs-async-rl/judge-service-venv/bin/python", judge_config=CONFIG,
    )
    try:
        request = urllib.request.Request(
            config["overrides"]["rm_url"],
            data=json.dumps({"question_key": QUESTION, "final_answer": content["candidate_solution"]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=1800) as response:
            result = validate_reward(json.load(response))
        receipt = completed_judge_receipt(folder, IDENTITY, 0)
        before, after = original["payload"], receipt["payload"]
        assert {k:v for k,v in before.items() if k != "max_completion_tokens"} == {
            k:v for k,v in after.items() if k != "max_completion_tokens"
        }
        result.update(http_status=200, exact_scoring_content_preserved=True,
                      final_max_completion_tokens=after["max_completion_tokens"])
    finally:
        service.terminate()
        service.wait(timeout=15)
    result["control_service_closed"] = True
    result["scope"] = "Saved-answer replay only. No new generator sample or optimizer update."
    save(RUN / "scorer-recovery-control.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
    if "--finish-via-service" in sys.argv:
        finish_via_service()
