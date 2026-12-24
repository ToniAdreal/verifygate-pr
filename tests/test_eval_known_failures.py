import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_harness as eh

TODAY = date(2026, 12, 24)


def make_case(case_id, passed, critical=False, weight=None):
    case = {
        "id": case_id,
        "kind": "identity",
        "request": {"prompt": f"case {case_id}"},
        "response": {"model": "model-x" if passed else "model-y", "content": "x"},
        "expect": {"model": "model-x"},
    }
    if critical:
        case["critical"] = True
    if weight is not None:
        case["weight"] = weight
    return case


def dataset(cases):
    return {"suite": "known-fail-suite", "seed": 7, "cases": cases}


def registry(*entries):
    return {"version": 1, "known_failures": list(entries)}


def entry(case_id, expires_on="2027-01-31", owner="evals", reason="pre-existing"):
    return {
        "case_id": case_id,
        "reason": reason,
        "owner": owner,
        "expires_on": expires_on,
    }


class KnownFailureGateTests(unittest.TestCase):
    def test_known_failure_visible_but_not_blocking(self):
        report = eh.run_evals(dataset([make_case("a", True), make_case("b", False)]))
        self.assertEqual(report["score"], 50.0)
        gate = eh.evaluate_gate(report, known_failures=registry(entry("b")), today=TODAY)
        self.assertTrue(gate["passed"], gate["reasons"])
        known = gate["known_failures"]
        self.assertEqual([e["case_id"] for e in known["known_failures"]], ["b"])
        self.assertEqual(known["new_failures"], [])
        self.assertEqual(known["adjusted_score"], 100.0)
        self.assertFalse(known["blocking"])
        # Raw score still counts the failure; only the gate adjusts.
        self.assertEqual(report["score"], 50.0)

    def test_new_failure_blocks_even_with_registry(self):
        report = eh.run_evals(
            dataset([make_case("a", True), make_case("b", False), make_case("c", False)])
        )
        gate = eh.evaluate_gate(report, known_failures=registry(entry("b")), today=TODAY)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["known_failures"]["new_failures"], ["c"])
        self.assertTrue(any("'c'" in r and "not in the known-failure" in r for r in gate["reasons"]))

    def test_fixed_known_failure_named_for_cleanup_not_blocking(self):
        report = eh.run_evals(dataset([make_case("a", True), make_case("b", True)]))
        gate = eh.evaluate_gate(report, known_failures=registry(entry("b")), today=TODAY)
        self.assertTrue(gate["passed"], gate["reasons"])
        self.assertEqual(gate["known_failures"]["cleanup"], ["b"])
        self.assertEqual([e["case_id"] for e in gate["known_failures"]["fixed"]], ["b"])

    def test_missing_registered_case_named_for_cleanup(self):
        report = eh.run_evals(dataset([make_case("a", True)]))
        known = eh.evaluate_known_failures(report, registry(entry("gone")), today=TODAY)
        self.assertEqual(known["cleanup"], ["gone"])
        self.assertEqual([e["case_id"] for e in known["missing"]], ["gone"])
        self.assertFalse(known["blocking"])

    def test_expiry_day_still_live_day_after_blocks(self):
        report = eh.run_evals(dataset([make_case("a", True), make_case("b", False)]))
        reg = registry(entry("b", expires_on="2026-12-24"))
        on_day = eh.evaluate_gate(report, known_failures=reg, today=date(2026, 12, 24))
        self.assertTrue(on_day["passed"], on_day["reasons"])
        after = eh.evaluate_gate(report, known_failures=reg, today=date(2026, 12, 25))
        self.assertFalse(after["passed"])
        self.assertEqual([e["case_id"] for e in after["known_failures"]["expired"]], ["b"])
        self.assertEqual(after["known_failures"]["new_failures"], ["b"])
        self.assertTrue(any("expired on 2026-12-24" in r for r in after["reasons"]))

    def test_critical_known_failure_excluded_new_critical_blocks(self):
        report = eh.run_evals(
            dataset([make_case("a", True), make_case("b", False, critical=True)])
        )
        gate = eh.evaluate_gate(report, known_failures=registry(entry("b")), today=TODAY)
        self.assertTrue(gate["passed"], gate["reasons"])
        unregistered = eh.evaluate_gate(report, known_failures=registry(), today=TODAY)
        self.assertFalse(unregistered["passed"])
        self.assertTrue(any("critical case 'b'" in r for r in unregistered["reasons"]))

    def test_adjusted_score_is_weighted(self):
        report = eh.run_evals(
            dataset(
                [
                    make_case("a", True, weight=3),
                    make_case("b", False, weight=1),
                    make_case("c", False, weight=1),
                ]
            )
        )
        known = eh.evaluate_known_failures(report, registry(entry("b")), today=TODAY)
        # Excluding b: 3 passed of 4 gated weight.
        self.assertEqual(known["adjusted_score"], 75.0)
        self.assertEqual(known["new_failures"], ["c"])

    def test_no_registry_gate_unchanged(self):
        report = eh.run_evals(dataset([make_case("a", True), make_case("b", False)]))
        gate = eh.evaluate_gate(report)
        self.assertFalse(gate["passed"])
        self.assertIsNone(gate["known_failures"])


class KnownFailureRegistryValidationTests(unittest.TestCase):
    def test_malformed_registries_fail_closed(self):
        bad = [
            None,
            [],
            {"version": 2, "known_failures": []},
            {"version": 1},
            {"version": 1, "known_failures": {}},
            {"version": 1, "known_failures": [], "extra": True},
            registry({"case_id": "b", "reason": "r", "owner": "o"}),
            registry(entry("")),
            registry(entry("b", reason="  ")),
            registry(entry("b", owner="")),
            registry(entry("b", expires_on="31-01-2027")),
            registry(entry("b", expires_on="2027-02-30")),
            registry(entry("b", expires_on=20270131)),
            registry(entry("b"), entry("b")),
            registry({**entry("b"), "until": "2027-01-31"}),
        ]
        for data in bad:
            with self.assertRaises(eh.FixtureError, msg=repr(data)):
                eh.load_known_fail_registry(data)

    def test_registry_normalizes_and_sorts(self):
        loaded = eh.load_known_fail_registry(
            registry(entry("z", reason="  why  "), entry("a"))
        )
        self.assertEqual([e["case_id"] for e in loaded["known_failures"]], ["a", "z"])
        self.assertEqual(loaded["known_failures"][1]["reason"], "why")


class KnownFailureCliTests(unittest.TestCase):
    def _write(self, tmp, name, data):
        path = Path(tmp) / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    def test_cli_known_failure_passes_and_reports_three_buckets(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixtures = self._write(
                tmp,
                "fixtures.json",
                dataset([make_case("a", True), make_case("b", False), make_case("c", True)]),
            )
            reg = self._write(tmp, "known.json", registry(entry("b"), entry("c")))
            out = str(Path(tmp) / "report.json")
            md = str(Path(tmp) / "report.md")
            code = eh.main(
                [
                    "--fixtures", fixtures,
                    "--known-failures", reg,
                    "--today", "2026-12-24",
                    "--json-out", out,
                    "--md-out", md,
                ]
            )
            self.assertEqual(code, 0)
            payload = json.loads(Path(out).read_text(encoding="utf-8"))
            self.assertTrue(payload["gate"]["passed"])
            self.assertEqual(payload["report"]["score"], 66.67)
            self.assertEqual(payload["known_failures"]["adjusted_score"], 100.0)
            self.assertEqual(payload["known_failures"]["cleanup"], ["c"])
            markdown = Path(md).read_text(encoding="utf-8")
            self.assertIn("## Known-failure baseline", markdown)
            self.assertIn("known failure `b`", markdown)
            self.assertIn("cleanup: `c`", markdown)

    def test_cli_new_failure_and_expired_exit_1_malformed_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixtures = self._write(
                tmp, "fixtures.json", dataset([make_case("a", True), make_case("b", False)])
            )
            empty = self._write(tmp, "empty.json", registry())
            self.assertEqual(
                eh.main(["--fixtures", fixtures, "--known-failures", empty,
                         "--today", "2026-12-24", "--md-out", str(Path(tmp) / "m.md")]),
                1,
            )
            expired = self._write(
                tmp, "expired.json", registry(entry("b", expires_on="2026-12-01"))
            )
            self.assertEqual(
                eh.main(["--fixtures", fixtures, "--known-failures", expired,
                         "--today", "2026-12-24", "--md-out", str(Path(tmp) / "m2.md")]),
                1,
            )
            malformed = self._write(tmp, "bad.json", {"version": 1, "known_failures": [{"case_id": "b"}]})
            self.assertEqual(
                eh.main(["--fixtures", fixtures, "--known-failures", malformed]),
                2,
            )

    def test_bundled_example_registry_covers_run2_failure(self):
        code = eh.main(
            [
                "--fixtures", str(ROOT / "examples/evals/fixtures-run2.json"),
                "--known-failures", str(ROOT / "examples/evals/known-failures.json"),
                "--today", "2026-12-24",
                "--md-out", "/dev/null",
            ]
        )
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
