"""Summarize a VerifyGate evidence record for GitHub Actions.

Reads the sealed record JSON and the output of `verifygate verify`,
writes a step-summary card (verdict, per-check rows, hash-chain state,
record hash), and emits action outputs: verdict, record_hash,
record_path, integrity.
"""

from __future__ import annotations

import json
import os
import sys


def main() -> int:
    record_path = sys.argv[1] if len(sys.argv) > 1 else "evidence-record.json"
    verify_path = sys.argv[2] if len(sys.argv) > 2 else "verify-output.txt"

    with open(record_path, encoding="utf-8") as fh:
        record = json.load(fh)

    verify_text = ""
    if os.path.exists(verify_path):
        with open(verify_path, encoding="utf-8", errors="replace") as fh:
            verify_text = fh.read()

    integrity = "INTACT" if "RECORD INTACT" in verify_text else "UNVERIFIED"
    verdict = record.get("verdict", "FAIL")
    record_hash = record.get("record_hash", "")

    header = next((e for e in record.get("entries", []) if e.get("kind") == "header"), {})
    checks = [e for e in record.get("entries", []) if e.get("kind") == "check"]

    lines = [
        "## VerifyGate PR",
        "",
        f"**Verdict: {verdict}** · Hash chain: {integrity} · Spec: `{header.get('spec_name', '')}`",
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

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a", encoding="utf-8") as fh:
            fh.write(f"verdict={verdict}\n")
            fh.write(f"record_hash={record_hash}\n")
            fh.write(f"record_path={record_path}\n")
            fh.write(f"integrity={integrity}\n")

    print(f"verdict={verdict} integrity={integrity} record={record_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
