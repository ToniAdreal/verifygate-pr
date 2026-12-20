"""Fail-closed validation tests for summarize.py and publish_evidence.py."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import publish_evidence as pe
import summarize as sm

GOOD_HASH = "a" * 64


def good_record():
    return {
        "verdict": "PASS",
        "record_hash": GOOD_HASH,
        "created_at": "2026-12-20T00:00:00+00:00",
        "entries": [
            {"kind": "header", "spec_name": "demo-spec", "mode": "judge"},
            {
                "kind": "check", "name": "unit", "command": "make test",
                "exit_code": 0, "duration_ms": 120, "verdict": "PASS",
            },
            {
                "kind": "check", "name": "lint", "command": "make lint",
                "exit_code": 0, "duration_ms": 40, "verdict": "PASS",
            },
        ],
    }


def run_summarize(record, verify_text="RECORD INTACT\n"):
    with tempfile.TemporaryDirectory() as tmp:
        record_path = os.path.join(tmp, "record.json")
        verify_path = os.path.join(tmp, "verify.txt")
        output_path = os.path.join(tmp, "output.txt")
        with open(record_path, "w", encoding="utf-8") as fh:
            json.dump(record, fh)
        with open(verify_path, "w", encoding="utf-8") as fh:
            fh.write(verify_text)
        env = dict(os.environ, GITHUB_OUTPUT=output_path)
        env.pop("GITHUB_STEP_SUMMARY", None)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "summarize.py"), record_path, verify_path],
            capture_output=True, text=True, env=env,
        )
        outputs = ""
        if os.path.exists(output_path):
            with open(output_path, encoding="utf-8") as fh:
                outputs = fh.read()
        return proc, outputs


class ValidateRecordTests(unittest.TestCase):
    def test_valid_pass_record_has_no_errors(self):
        self.assertEqual(sm.validate_record(good_record()), [])

    def test_pass_with_unverified_chain_downgrades_to_fail(self):
        verdict, reason = sm.effective_verdict(good_record(), "UNVERIFIED")
        self.assertEqual(verdict, "FAIL")
        self.assertIn("UNVERIFIED", reason)

    def test_pass_with_intact_chain_stays_pass(self):
        verdict, reason = sm.effective_verdict(good_record(), "INTACT")
        self.assertEqual((verdict, reason), ("PASS", ""))

    def test_zero_checks_rejected(self):
        record = good_record()
        record["entries"] = [record["entries"][0]]
        errors = sm.validate_record(record)
        self.assertTrue(any("at least one check" in e for e in errors), errors)

    def test_missing_header_rejected(self):
        record = good_record()
        record["entries"] = record["entries"][1:]
        errors = sm.validate_record(record)
        self.assertTrue(any("header" in e for e in errors), errors)

    def test_bad_verdict_rejected(self):
        record = good_record()
        record["verdict"] = "MAYBE"
        errors = sm.validate_record(record)
        self.assertTrue(any("verdict must be" in e for e in errors), errors)

    def test_entries_not_a_list_rejected(self):
        record = good_record()
        record["entries"] = {"kind": "header"}
        self.assertEqual(sm.validate_record(record), ["entries must be a list"])

    def test_record_not_an_object_rejected(self):
        self.assertEqual(sm.validate_record([1, 2]), ["record is not a JSON object"])

    def test_pass_with_failing_check_rejected(self):
        record = good_record()
        record["entries"][2]["verdict"] = "FAIL"
        record["entries"][2]["exit_code"] = 1
        errors = sm.validate_record(record)
        self.assertTrue(any("requires every check" in e for e in errors), errors)

    def test_missing_record_hash_rejected(self):
        record = good_record()
        record["record_hash"] = ""
        errors = sm.validate_record(record)
        self.assertTrue(any("record_hash" in e for e in errors), errors)

    def test_check_field_types_enforced(self):
        record = good_record()
        record["entries"][1]["exit_code"] = "0"
        record["entries"][1]["duration_ms"] = -5
        errors = sm.validate_record(record)
        self.assertTrue(any("exit_code must be an integer" in e for e in errors), errors)
        self.assertTrue(any("duration_ms" in e for e in errors), errors)


class SummarizeCliTests(unittest.TestCase):
    def test_valid_record_exits_zero_with_pass_output(self):
        proc, outputs = run_summarize(good_record())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("verdict=PASS", outputs)
        self.assertIn(f"record_hash={GOOD_HASH}", outputs)

    def test_unverified_chain_never_outputs_pass(self):
        proc, outputs = run_summarize(good_record(), verify_text="chain broken\n")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("verdict=FAIL", outputs)
        self.assertNotIn("verdict=PASS", outputs)

    def test_invalid_record_exits_two_and_outputs_fail(self):
        record = good_record()
        record["entries"] = [record["entries"][0]]
        proc, outputs = run_summarize(record)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("verdict=FAIL", outputs)
        self.assertIn("at least one check", proc.stderr)


class PublishGateTests(unittest.TestCase):
    def test_valid_record_is_publishable(self):
        self.assertEqual(pe.validate_publishable(good_record()), [])

    def test_path_traversal_hash_rejected(self):
        record = good_record()
        record["record_hash"] = "../../evil"
        errors = pe.validate_publishable(record)
        self.assertTrue(any("record_hash" in e for e in errors), errors)

    def test_empty_hash_rejected(self):
        record = good_record()
        record["record_hash"] = ""
        self.assertTrue(pe.validate_publishable(record))

    def test_bad_verdict_rejected(self):
        record = good_record()
        record["verdict"] = "PASS-ish"
        errors = pe.validate_publishable(record)
        self.assertTrue(any("verdict must be" in e for e in errors), errors)

    def test_traversal_record_exits_two_before_any_git_work(self):
        record = good_record()
        record["record_hash"] = "../escape"
        with tempfile.TemporaryDirectory() as tmp:
            record_path = os.path.join(tmp, "record.json")
            verify_path = os.path.join(tmp, "verify.txt")
            with open(record_path, "w", encoding="utf-8") as fh:
                json.dump(record, fh)
            with open(verify_path, "w", encoding="utf-8") as fh:
                fh.write("RECORD INTACT\n")
            proc = subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts" / "publish_evidence.py"),
                    "--record", record_path, "--verify-output", verify_path,
                    "--viewer-dir", str(ROOT / "docs"), "--repo", "ToniAdreal/verifygate-pr",
                ],
                capture_output=True, text=True, cwd=tmp,
            )
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertIn("refusing to publish", proc.stderr)
            self.assertEqual(sorted(os.listdir(tmp)), ["record.json", "verify.txt"])


if __name__ == "__main__":
    unittest.main()
