import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from experiments.tcs_async_rl.judge_client import request_chat


class JudgeFailureDiagnosticsTests(unittest.TestCase):
    def test_distinct_429_limits_keep_only_known_codes(self):
        for code in (
            "organization_usage_limit_exceeded",
            "organization_spend_limit_exceeded",
            "project_spend_limit_exceeded",
            "api_key_spend_limit_exceeded",
            "credit_balance_exhausted",
            "slow_down",
        ):
            body = {"error": {"code": code, "message": "private data"}}
            error = urllib.error.HTTPError("https://example.invalid", 429, "", {}, io.BytesIO(json.dumps(body).encode()))
            with patch("urllib.request.urlopen", side_effect=error):
                result = request_chat({"model": "judge"}, key="unused-test-key")
            self.assertEqual(result["provider_error"]["code"], code)
            self.assertNotIn("private", json.dumps(result))

    def test_failed_request_keeps_categories_without_echoed_secrets(self):
        payload = {"model": "judge", "messages": []}
        body = {
            "error": {
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
                "param": "messages[1].content",
                "message": "echoed-private-key-and-input",
            }
        }
        error = urllib.error.HTTPError(
            "https://example.invalid",
            400,
            "echoed-private-key-and-input",
            {"x-request-id": "diagnostic-id", "Authorization": "private-header"},
            io.BytesIO(json.dumps(body).encode()),
        )
        with patch("urllib.request.urlopen", side_effect=error):
            result = request_chat(payload, key="unused-test-key")
        self.assertEqual(
            result,
            {
                "http_status": 400,
                "request_id": "diagnostic-id",
                "provider_error": {
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                    "parameter": "messages",
                },
            },
        )
        self.assertNotIn("private", json.dumps(result))

    def test_limit_classification_never_keeps_provider_text(self):
        for phrase, result in (("monthly budget", "account_limit"), ("requests per minute", "transient_limit"),
                               ("server overloaded", "capacity"), ("unrecognized", None)):
            body = {"error": {"message": phrase + " private echoed data"}}
            error = urllib.error.HTTPError("https://example.invalid", 429, "", {}, io.BytesIO(json.dumps(body).encode()))
            with patch("urllib.request.urlopen", side_effect=error):
                output = request_chat({"model": "judge"}, key="unused-test-key")
                self.assertEqual(output["provider_error"].get("limit_category"), result)
                self.assertNotIn("private", json.dumps(output))

    def test_unknown_fields_and_non_json_errors_cannot_echo_inputs(self):
        for raw, expected in (
            (b'{"error":{"type":"private","code":"private","param":"private"}}', {"type": None, "code": None, "parameter": None}),
            (b"private-not-json", {}),
            (b"[]", {}),
        ):
            with self.subTest(raw=raw):
                error = urllib.error.HTTPError("https://example.invalid", 400, "private", {}, io.BytesIO(raw))
                with patch("urllib.request.urlopen", side_effect=error):
                    result = request_chat({"model": "judge"}, key="unused-test-key")
                self.assertEqual(result["provider_error"], expected)
                self.assertNotIn("private", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
