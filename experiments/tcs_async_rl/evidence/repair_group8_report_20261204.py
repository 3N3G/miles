"""Correct a legacy report description while retaining the prior immutable snapshot."""

import datetime
import fcntl
import hashlib
import json
import shutil
from pathlib import Path

from experiments.tcs_async_rl.analyze_rl import analyze
from experiments.tcs_async_rl.rl_archive import archive_snapshot


def main():
    directory = Path("/home/ubuntu/.cache/miles/tcs-async-rl/runs/easy-medium-group8-v3")
    receipt = json.loads((directory / "submission.json").read_text())
    assert receipt["job_id"] == "586789"
    assert receipt["session_uuid"] == "01a1ed24-1032-7731-910b-824f484f5f71"
    with (directory / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = json.loads((directory / "terminal-archive-repair-complete.json").read_text())
        for source, target in [
            ("REPORT.md", "REPORT-before-setup-description-repair.md"),
            ("terminal-archive-repair-complete.json", "terminal-archive-before-report-fix.json"),
        ]:
            assert not (directory / target).exists()
            shutil.copy2(directory / source, directory / target)
        before = hashlib.sha256((directory / "REPORT.md").read_bytes()).hexdigest()
        analyze(directory)
        report = (directory / "REPORT.md").read_text()
        assert "Qwen/Qwen3.5-4B" in report
        assert "8 answers per problem and 32 problem draws" in report
        assert "gpt-6-luna at high effort" in report
        assert "one labeled-reference presentation" in report
        assert "Initial easy-only" not in report and "medium effort" not in report
        repair = {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                  "reason": "The old report generator hardcoded historical group32/easy-only/Luna-medium/anonymous-pair descriptions. Read actual saved setup instead.",
                  "previous_verified_archive": previous["archive"], "previous_report_sha256": before,
                  "corrected_report_sha256": hashlib.sha256(report.encode()).hexdigest(),
                  "new_gpu_submissions": 0, "new_inference_or_judge_calls": 0,
                  "validation": "Three focused report tests and Ruff pass; the actual regenerated text is asserted against the frozen runtime setup."}
        (directory / "report-description-repair.json").write_text(json.dumps(repair, indent=2) + "\n")
        publication = archive_snapshot(directory)
        complete = {**previous, "at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                    "archive": publication, "report_description_repaired": True,
                    "previous_archive": previous["archive"]}
        (directory / "terminal-archive-repair-complete.json").write_text(json.dumps(complete, indent=2) + "\n")
        print(json.dumps(complete), flush=True)


if __name__ == "__main__":
    main()
