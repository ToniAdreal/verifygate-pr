"""Summarize a VerifyGate evidence record for GitHub Actions.

Reads the sealed record JSON and the output of `verifygate verify`,
validates the record fail-closed, writes a step-summary card (verdict,
per-check rows, hash-chain state, record hash), and emits action
outputs: verdict, record_hash, record_path, integrity.

Fail-closed rules: a malformed record never produces PASS. Validation
failures exit 2 with named errors, and a record whose hash chain is
not INTACT is downgraded to FAIL with the reason shown.
"""

from __future__ import annotations

import json
import os
import re
import sys

VERDICTS = ("PASS", "FAIL")
RECORD_HASH_RE = re.compile(r"^[0-9a-f]{16,128}$")


def validate_record(record: object) -> list[str]:
    """Return named validation errors for a record; empty means valid."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["record is not a JSON object"]

    verdict = record.get("verdict")
    if verdict not in VERDICTS:
        errors.append(f"verdict must be one of {VERDICTS}, got {verdict!r}")

    record_hash = record.get("record_hash")
    if not isinstance(record_hash, str) or not RECORD_HASH_RE.match(record_hash):
        errors.append("record_hash must be 16-128 lowercase hex characters")

    entries = record.get("entries")
    if not isinstance(entries, list):
        errors.append("entries must be a list")
        return errors

    headers = [e for e in entries if isinstance(e, dict) and e.get("kind") == "header"]
    checks = [e for e in entries if isinstance(e, dict) and e.get("kind") == "check"]
    if not headers:
        errors.append("entries must contain at least one header entry")
    elif not isinstance(headers[0].get("spec_name"), str) or not headers[0]["spec_name"]:
        errors.append("header.spec_name must be a non-empty string")
    if not checks:
        errors.append("entries must contain at least one check entry")

    for i, check in enumerate(checks):
        label = f"check[{i}]"
        if not isinstance(check.get("name"), str) or not check["name"]:
            errors.append(f"{label}.name must be a non-empty string")
        if not isinstance(check.get("command"), str):
            errors.append(f"{label}.command must be a string")
        exit_code = check.get("exit_code")
        if not isinstance(exit_code, int) or isinstance(exit_code, bool):
            errors.append(f"{label}.exit_code must be an integer")
        duration = check.get("duration_ms")
        if not isinstance(duration, (int, float)) or isinstance(duration, bool) or duration < 0:
            errors.append(f"{label}.duration_ms must be a non-negative number")
        if check.get("verdict") not in VERDICTS:
            errors.append(f"{label}.verdict must be one of {VERDICTS}, got {check.get('verdict')!r}")

    if verdict == "PASS" and checks and not all(c.get("verdict") == "PASS" for c in checks):
        errors.append("verdict PASS requires every check verdict to be PASS")

    return errors


def effective_verdict(record: dict, integrity: str) -> tuple[str, str]:
    """Return (verdict, downgrade_reason). Non-INTACT chains never PASS."""
    verdict = record.get("verdict", "FAIL")
    if integrity != "INTACT" and verdict == "PASS":
        return "FAIL", f"hash chain is {integrity}, not INTACT; PASS requires an intact chain"
    return verdict, ""


def _write_outputs(verdict: str, record_hash: str, record_path: str, integrity: str) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a", encoding="utf-8") as fh:
            fh.write(f"verdict={verdict}\n")
            fh.write(f"record_hash={record_hash}\n")
            fh.write(f"record_path={record_path}\n")
            fh.write(f"integrity={integrity}\n")


def _write_summary(lines: list[str]) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


def main() -> int:
    record_path = sys.argv[1] if len(sys.argv) > 1 else "evidence-record.json"
    verify_path = sys.argv[2] if len(sys.argv) > 2 else "verify-output.txt"

    try:
        with open(record_path, encoding="utf-8") as fh:
            record = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read evidence record {record_path}: {exc}", file=sys.stderr)
        _write_outputs("FAIL", "", record_path, "UNVERIFIED")
        return 2

    verify_text = ""
    if os.path.exists(verify_path):
        with open(verify_path, encoding="utf-8", errors="replace") as fh:
            verify_text = fh.read()
    integrity = "INTACT" if "RECORD INTACT" in verify_text else "UNVERIFIED"

    errors = validate_record(record)
    if errors:
        for error in errors:
            print(f"error: invalid evidence record: {error}", file=sys.stderr)
        _write_summary([
            "## VerifyGate PR",
            "",
            "**Verdict: FAIL** · Evidence record failed validation (fail-closed):",
            "",
            *[f"- {error}" for error in errors],
        ])
        _write_outputs("FAIL", "", record_path, integrity)
        return 2

    verdict, downgrade_reason = effective_verdict(record, integrity)
    record_hash = record["record_hash"]
    header = next(e for e in record["entries"] if e.get("kind") == "header")
    checks = [e for e in record["entries"] if e.get("kind") == "check"]

    lines = [
        "## VerifyGate PR",
        "",
        f"**Verdict: {verdict}** · Hash chain: {integrity} · Spec: `{header.get('spec_name', '')}`",
    ]
    if downgrade_reason:
        lines += ["", f"Downgraded from PASS: {downgrade_reason}."]
    lines += [
        "",
        "| Check | Command | Exit | Duration | Verdict |",
        "|---|---|---|---|---|",
    ]
    for c in checks:
        lines.append(
            f"| {c.get('name', '')} | `{c.get('command', '')}` | {c.get('exit_code', '')} "
            f"| {c.get('duration_ms', 0) / 1000:.1f}s | {c.get('verdict', '')} |"
        )
    lines += [
        "",
        f"Evidence record: `{record_hash}` (artifact `verifygate-evidence`).",
        "Replay it yourself: `python3 -m verifygate replay --record evidence-record.json --spec <spec> --candidate <dir>`.",
        "",
        "Evidence only. The viewer never changes the verdict; deterministic checks decide PASS or FAIL.",
    ]
    _write_summary(lines)
    _write_outputs(verdict, record_hash, record_path, integrity)

    print(f"verdict={verdict} integrity={integrity} record={record_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
