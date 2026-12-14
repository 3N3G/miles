"""VM-only credential loading and receipt-preserving OpenAI judge requests.

The user authorized this local loader on 2026-11-18. It never exports credentials
to the cluster, command arguments, saved requests, or result artifacts.
"""

import argparse
import json
import os
import re
import shlex
import urllib.error
import urllib.request
from pathlib import Path

PROVIDER_VARIABLES = {"OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"}
ERROR_TYPES = {
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "not_found_error",
    "rate_limit_error",
    "server_error",
    "api_error",
}
ERROR_CODES = {
    "context_length_exceeded",
    "invalid_value",
    "unsupported_value",
    "unsupported_parameter",
    "missing_required_parameter",
    "model_not_found",
    "invalid_api_key",
    "insufficient_quota",
    "organization_usage_limit_exceeded",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded",
    "credit_balance_exhausted",
    "rate_limit_exceeded",
    "slow_down",
    "content_policy_violation",
    "invalid_prompt",
    "server_error",
}


def _error_fields(error, payload):
    """Keep fixed diagnostic categories, without echoed text or unknown values."""
    try:
        body = json.loads(error.read(65536))
    except (ValueError, OSError):
        return {}
    details = body.get("error") if isinstance(body, dict) else None
    if not isinstance(details, dict):
        return {}
    fields = {}
    for name, allowed in (("type", ERROR_TYPES), ("code", ERROR_CODES)):
        value = details.get(name)
        fields[name] = value if isinstance(value, str) and value in allowed else None
    parameter = details.get("param")
    root = re.split(r"[.\[]", parameter, maxsplit=1)[0] if isinstance(parameter, str) else None
    fields["parameter"] = root if root in payload else None
    if error.code == 429:
        # Different gateways use different strings. Return only fixed labels and
        # never any free-form messages, header values, or account identifiers.
        evidence = " ".join(str(details.get(k, "")) for k in ("type", "code", "message")).lower()
        for label, pattern in (
            ("account_limit", r"quota|bill(ing)?|credits?|spend|budget|balance|usage.limit"),
            ("transient_limit", r"per.minute|per.second|try.again.in|requests.per|tokens.per|retry.after"),
            ("capacity", r"capacity|overload|busy"),
        ):
            if re.search(pattern, evidence):
                fields["limit_category"] = label
                break
    return fields


def load_credentials(path):
    if path.is_symlink() or path.stat().st_uid != os.getuid():
        raise ValueError("Credential file must be owned by this user and must not be a symlink")
    credentials = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r"(?:export\s+)?([A-Z_]+)\s*=(.*)", line.strip())
        if match is None or match[1] not in PROVIDER_VARIABLES:
            continue
        parts = shlex.split(match[2], comments=True)
        if len(parts) != 1 or not parts[0] or any(char in parts[0] for char in "$`\n\r"):
            raise ValueError("Unsupported provider assignment")
        if match[1] in credentials:
            raise ValueError("Duplicate provider assignment")
        credentials[match[1]] = parts[0]
    return credentials


def metadata_check(credentials):
    checks = []
    probes = [
        ("OPENAI_API_KEY", "https://api.openai.com/v1/models/gpt-6-luna", "Authorization"),
        ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-argon", "x-goog-api-key"),
    ]
    for variable, url, header in probes:
        if variable not in credentials:
            checks.append({"variable": variable, "status": "absent"})
            continue
        value = f"Bearer {credentials[variable]}" if header == "Authorization" else credentials[variable]
        request = urllib.request.Request(url, headers={header: value})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                checks.append({"variable": variable, "http_status": response.status})
        except urllib.error.HTTPError as error:
            checks.append({"variable": variable, "http_status": error.code})
        except (urllib.error.URLError, TimeoutError) as error:
            checks.append({"variable": variable, "error_type": type(error).__name__})
    return checks


def request_chat(payload, *, key, endpoint="https://api.openai.com/v1/chat/completions", timeout=600):
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.load(response)
            return {
                "http_status": response.status,
                "body": {name: body.get(name) for name in ("id", "model", "choices", "usage")},
                "request_id": response.headers.get("x-request-id"),
            }
    except urllib.error.HTTPError as error:
        # Error messages can echo inputs or credentials. Retain only categories
        # from fixed allowlists, never messages, headers or unknown field values.
        return {
            "http_status": error.code,
            "request_id": error.headers.get("x-request-id"),
            "provider_error": _error_fields(error, payload),
        }
    except (urllib.error.URLError, TimeoutError) as error:
        return {"error_type": type(error).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path, default=Path.home() / ".config/api-keys.env")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = metadata_check(load_credentials(args.key_file))
    record = {
        "host": "VM",
        "scope": "Metadata GET only. No credential values or response bodies retained.",
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
