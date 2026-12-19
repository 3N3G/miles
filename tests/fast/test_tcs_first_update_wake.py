import json
import subprocess
from unittest.mock import Mock

import pytest

from experiments.tcs_async_rl.first_update_wake import deliver, ready


def test_waits_for_actual_optimizer_and_publication(tmp_path):
    state = {"training": {"valid_updates": 0}}
    (tmp_path / "handoff-state.json").write_text(json.dumps(state))
    events = tmp_path / "events/main.jsonl"
    events.parent.mkdir()
    events.write_text(json.dumps({"type": "inference_engine_weight_checksum", "rollout_id": -1}) + "\n")
    assert not ready(tmp_path)
    state["training"]["valid_updates"] = 1
    (tmp_path / "handoff-state.json").write_text(json.dumps(state))
    assert not ready(tmp_path)
    with events.open("a") as output:
        output.write(json.dumps({"type": "inference_engine_weight_checksum", "rollout_id": 0}) + "\npartial")
    assert ready(tmp_path)


def test_one_delivery_only_to_exact_owner(tmp_path):
    (tmp_path / "submission.json").write_text(json.dumps({"job_id": "602200", "session_uuid": "owner"}))
    path = tmp_path / "thread-notification-config.json"
    owner = {"job_id": "602200", "session_uuid": "owner", "thread_id": "other"}
    path.write_text(json.dumps(owner))
    invoke = Mock(return_value=subprocess.CompletedProcess([], 0, "queued", ""))
    with pytest.raises(ValueError, match="recorded owner"):
        deliver(tmp_path, invoke=invoke)
    invoke.assert_not_called()
    owner["thread_id"] = "owner"
    path.write_text(json.dumps(owner))
    deliver(tmp_path, invoke=invoke)
    deliver(tmp_path, invoke=invoke)
    invoke.assert_called_once()
    assert invoke.call_args.args[0][:4] == ["codex", "queue", "--thread", "owner"]


def test_waits_for_publication_beyond_restored_checkpoint(tmp_path):
    (tmp_path / "approved-config.json").write_text(json.dumps({"resume": {"iteration": 14}}))
    (tmp_path / "handoff-state.json").write_text(json.dumps({"training": {"valid_updates": 1}}))
    events = tmp_path / "events/main.jsonl"
    events.parent.mkdir()
    for step in (14, 15):
        with events.open("a") as output:
            output.write(json.dumps({"type": "inference_engine_weight_checksum", "rollout_id": step}) + "\n")
        assert ready(tmp_path) is (step == 15)
