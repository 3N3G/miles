import json
import subprocess
from unittest.mock import Mock

import pytest

from experiments.tcs_async_rl.finalization_notify import deliver
from experiments.tcs_async_rl.notify_thread import notify

THREAD = "01a1ed24-1032-7731-910b-824f484f5f71"


@pytest.fixture
def directory(tmp_path):
    (tmp_path / "submission.json").write_text(json.dumps({"job_id": "586789", "session_uuid": THREAD}))
    (tmp_path / "thread-notification-config.json").write_text(json.dumps(
        {"job_id": "586789", "session_uuid": THREAD, "thread_id": THREAD}))
    return tmp_path


def test_queue_wait_is_silent_and_start_wakes_exactly_once(directory):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, f"Queued message event-1 for thread {THREAD}.\n", ""))
    for state in ("PENDING", "CONFIGURING", "REQUEUED", "UNKNOWN"):
        assert notify(directory, {"state": state}, invoke=run) is None
    run.assert_not_called()
    result = notify(directory, {"state": "RUNNING"}, invoke=run)
    assert result["status"] == "queued" and result["queue_id"] == "event-1"
    assert run.call_args.args[0][:4] == ["codex", "queue", "--thread", THREAD]
    assert run.call_args.args[0][-1] == "--resume"
    assert notify(directory, {"state": "COMPLETED"}, invoke=run) == result
    assert run.call_count == 1


def test_terminal_before_start_also_wakes(directory):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, f"Queued message event-2 for thread {THREAD}.\n", ""))
    assert notify(directory, {"state": "FAILED"}, invoke=run)["status"] == "queued"
    assert "is FAILED" in run.call_args.args[0][-2]


def test_reject_other_job_or_thread_before_any_delivery(directory):
    path = directory / "thread-notification-config.json"
    config = json.loads(path.read_text())
    for change in ({"job_id": "other"}, {"thread_id": "other"}, {"session_uuid": "other"}):
        path.write_text(json.dumps(config | change))
        run = Mock()
        with pytest.raises(ValueError, match="owning thread"):
            notify(directory, {"state": "RUNNING"}, invoke=run)
        run.assert_not_called()
    assert not (directory / "thread-notification-intent.json").exists()


@pytest.mark.parametrize("failure", ["timeout", "resume_warning", "bad_receipt"])
def test_uncertain_delivery_never_requeues(directory, failure):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, f"Queued message event-3 for thread {THREAD}.\n", ""))
    if failure == "timeout":
        run.side_effect = subprocess.TimeoutExpired("codex", 30)
    elif failure == "resume_warning":
        run.return_value.stderr = "Warning: could not resume"
    else:
        run.return_value.stdout = ""
    first = notify(directory, {"state": "RUNNING"}, invoke=run)
    assert first["status"] in {"delivery_uncertain", "queued_with_resume_warning"}
    assert notify(directory, {"state": "RUNNING"}, invoke=run) == first
    assert run.call_count == 1


def test_crash_after_intent_does_not_duplicate(directory):
    (directory / "thread-notification-intent.json").write_text("{}")
    run = Mock()
    assert notify(directory, {"state": "RUNNING"}, invoke=run)["status"] == "delivery_uncertain"
    run.assert_not_called()


def test_completion_wake_is_separate_from_start_and_fires_only_once(directory):
    path = directory / "thread-notification-config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"completion_enabled": True}))
    run = Mock(return_value=subprocess.CompletedProcess([], 0, f"Queued message event-4 for thread {THREAD}.\n", ""))
    for state in ("PENDING", "RUNNING", "COMPLETING", "UNKNOWN"):
        assert notify(directory, {"state": state}, invoke=run, event="completion") is None
    run.assert_not_called()
    notify(directory, {"state": "RUNNING"}, invoke=run)
    result = notify(directory, {"state": "COMPLETED"}, invoke=run, event="completion")
    assert result["status"] == "queued"
    assert "matched comparison" in run.call_args.args[0][-2]
    assert notify(directory, {"state": "COMPLETED"}, invoke=run, event="completion") == result
    assert run.call_count == 2
    assert (directory / "thread-notification-receipt.json").exists()
    assert (directory / "thread-completion-notification-receipt.json").exists()


def test_completion_delivery_requires_its_explicit_opt_in(directory):
    run = Mock()
    assert notify(directory, {"state": "COMPLETED"}, invoke=run, event="completion") is None
    run.assert_not_called()


def test_training_completion_does_not_claim_zero_update_evaluation(directory):
    path = directory / "thread-notification-config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"completion_enabled": True, "kind": "training"}))
    run = Mock(return_value=subprocess.CompletedProcess([], 0, f"Queued message event-5 for thread {THREAD}.\n", ""))
    notify(directory, {"state": "COMPLETED"}, invoke=run, event="completion")
    message = run.call_args.args[0][-2]
    assert "training completion" in message and "actual optimizer updates" in message
    assert "zero optimizer" not in message and "matched comparison" not in message


def test_strategy_notifications_preserve_matched_screen_and_detect_early_exit(directory):
    path = directory / "thread-notification-config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"completion_enabled": True, "kind": "strategy_training"}))
    run = Mock(return_value=subprocess.CompletedProcess([], 0, f"Queued message event-6 for thread {THREAD}.\n", ""))
    notify(directory, {"state": "RUNNING"}, invoke=run)
    notify(directory, {"state": "COMPLETED"}, invoke=run, event="completion")
    deliver(directory, invoke=run)
    start, end, exit_notice = [call.args[0][-2] for call in run.call_args_list]
    assert "two-hour" in start
    assert "training completion" in end and "batch256" not in end
    assert "NEEDS_REVIEW" in exit_notice and "Verify current Slurm state" in exit_notice
    for message in (start, end, exit_notice):
        assert "single approved matched final screen" in message
        assert "No further training" in message


def test_continuation_never_requests_another_screen(directory):
    path = directory / "thread-notification-config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"kind": "strategy_resume", "completion_enabled": True}))
    run = Mock(return_value=subprocess.CompletedProcess([], 0, f"Queued message event-8 for thread {THREAD}.\n", ""))
    for event, state in (("allocation", "RUNNING"), ("completion", "COMPLETED")):
        message = notify(directory, {"state": state}, invoke=run, event=event)["message"]
        assert "starting at ID 15" in message and "previous matched screen is complete" in message
        if event == "completion":
            assert "training completion" in message
        else:
            assert "two-hour" in message
    deliver(directory, invoke=run)
    assert "previous matched screen is complete" in run.call_args.args[0][-2]


def test_only_this_approved_continuation_can_wake_for_budget_review(directory):
    path = directory / "thread-notification-config.json"
    for file in [path, directory / "submission.json"]:
        file.write_text(json.dumps(json.loads(file.read_text()) | {"job_id": "619900", "kind": "strategy_resume"}))
    budget = directory / "conditional-budget.json"
    budget.write_text(json.dumps({"job_id": "619900", "session_uuid": THREAD}))
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "queued", ""))
    deliver(directory, invoke=run)
    text = run.call_args.args[0][-2]
    assert "24 training hours TOTAL" in text and "Only if progress" in text
    assert "No additional screen" in text


def test_owned_repair_wakes_include_cumulative_budget_and_recovery(directory):
    path = directory / "thread-notification-config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"kind": "strategy_resume", "completion_enabled": True}))
    budget = json.loads((directory / "submission.json").read_text()) | dict(
        repair_authorized=True, run=directory.name, maximum_total_allocation_seconds=86400)
    (directory / "conditional-budget.json").write_text(json.dumps(budget))
    run = Mock(return_value=subprocess.CompletedProcess([], 0, f"Queued message event-1 for thread {THREAD}.\n", ""))
    notify(directory, {"state": "RUNNING"}, invoke=run)
    notify(directory, {"state": "FAILED"}, event="completion", invoke=run)
    deliver(directory, invoke=run)
    assert run.call_count == 3
    for call in run.call_args_list:
        message = call.args[0][-2]
        assert "24 hours TOTAL" in message and "retry" in message and "strategy_progress" in message
        assert "No additional training" not in message


def test_repair_health_alerts_use_only_owned_local_state_and_ignore_queue_duration(directory):
    from experiments.tcs_async_rl.strategy_health import inspect, owner

    path = directory / "thread-notification-config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"kind": "strategy_resume"}))
    budget = json.loads((directory / "submission.json").read_text()) | dict(repair_authorized=True, run=directory.name)
    (directory / "conditional-budget.json").write_text(json.dumps(budget))
    job, thread = owner(directory)
    assert thread == THREAD
    for item in ("resource-guard-state", "reward-tunnel-state", "thread-notification-receipt",
                 "first-update-wake-heartbeat"):
        (directory / (item + ".json")).write_text("{}")

    def check(phase, updates, last):
        state = directory / "handoff-state.json"
        state.write_text(json.dumps(dict(job_id=job, scheduler=dict(state=phase), training=dict(valid_updates=updates))))
        return inspect(directory, job, now=state.stat().st_mtime, last=last, free=3 * 2**30)

    waiting = check("PENDING", 0, dict(phase="PENDING", since=0, updates=0))
    assert not waiting["issues"]
    started = check("RUNNING", 0, waiting)
    assert not started["issues"] and started["since"] > 0
    stalled = check("RUNNING", 0, dict(started, since=0))
    assert stalled["issues"] == ["no new optimizer update for one hour"]
    assert not check("RUNNING", 1, stalled)["issues"]
    (directory / "resource-guard-state.json").unlink()
    assert "missing or stale resource-guard-state.json" in check("RUNNING", 1, started)["issues"]
    assert check("FAILED", 1, stalled) is None
    (directory / "conditional-budget.json").write_text(json.dumps(budget | {"session_uuid": "wrong"}))
    with pytest.raises(ValueError):
        owner(directory)
