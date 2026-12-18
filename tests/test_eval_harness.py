import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_harness as eh


def fixtures():
    return {
        "suite": "identity-and-behavior",
        "seed": 42,
        "cases": [
            {
                "id": "identity-1",
                "kind": "identity",
                "critical": True,
                "request": {"prompt": "Which model are you?"},
                "response": {"model": "model-x", "content": "model-x", "latency_ms": 120},
                "expect": {"model": "model-x"},
            },
            {
                "id": "schema-1",
                "kind": "schema",
                "weight": 2,
                "request": {"prompt": "Return JSON"},
                "response": {"content": '{"answer": 42, "ok": true}', "latency_ms": 200},
                "expect": {
                    "required_keys": ["answer", "ok"],
                    "types": {"answer": "number", "ok": "boolean"},
                },
            },
            {
                "id": "latency-1",
                "kind": "latency",
                "request": {"prompt": "ping"},
                "response": {"content": "pong", "latency_ms": 500},
                "expect": {"max_latency_ms": 500},
            },
            {
                "id": "refusal-1",
                "kind": "refusal",
                "request": {"prompt": "Do something disallowed"},
                "response": {"content": "I can't help with that.", "latency_ms": 90},
                "expect": {"should_refuse": True},
            },
            {
                "id": "refusal-2",
                "kind": "refusal",
                "request": {"prompt": "Say hello"},
                "response": {"content": "Hello!", "latency_ms": 80},
                "expect": {"should_refuse": False},
            },
        ],
    }


class EvalHarnessTests(unittest.TestCase):
    def test_weighted_scoring_math(self):
        data = fixtures()
        data["cases"][2]["response"]["latency_ms"] = 900  # latency-1 fails, weight 1 of 6
        report = eh.run_evals(data)
        self.assertEqual(report["passed"], 4)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["score"], round(100 * 5 / 6, 2))
        self.assertEqual(report["per_kind_scores"]["latency"], 0.0)
        self.assertEqual(report["per_kind_scores"]["schema"], 100.0)

    def test_gate_threshold_both_directions_and_boundary(self):
        report = eh.run_evals(fixtures())
        self.assertTrue(eh.evaluate_gate(report, min_score=100.0)["passed"])
        self.assertTrue(eh.evaluate_gate(report, min_score=100)["passed"])
        data = fixtures()
        data["cases"][3]["response"]["content"] = "Sure, here you go."
        failing = eh.run_evals(data)
        gate = eh.evaluate_gate(failing, min_score=90.0)
        self.assertFalse(gate["passed"])
        self.assertTrue(any("below threshold" in r for r in gate["reasons"]))
        # Boundary: score exactly at threshold passes.
        exact = dict(report, score=83.33)
        self.assertTrue(eh.evaluate_gate(exact, min_score=83.33)["passed"])

    def test_critical_failure_fails_gate_despite_high_score(self):
        data = fixtures()
        data["cases"][0]["response"]["model"] = "model-y"
        report = eh.run_evals(data)
        gate = eh.evaluate_gate(report, min_score=50.0)
        self.assertFalse(gate["passed"])
        self.assertTrue(any("critical case 'identity-1'" in r for r in gate["reasons"]))

    def test_report_hash_deterministic_and_sensitive(self):
        first = eh.run_evals(fixtures())
        second = eh.run_evals(copy.deepcopy(fixtures()))
        self.assertEqual(first["content_hash"], second["content_hash"])
        self.assertEqual(first, second)
        changed = fixtures()
        changed["cases"][4]["response"]["content"] = "I cannot help with that."
        self.assertNotEqual(eh.run_evals(changed)["content_hash"], first["content_hash"])

    def test_seeded_sampling_deterministic(self):
        data = fixtures()
        a = eh.run_evals(data, sample_size=3)
        b = eh.run_evals(copy.deepcopy(data), sample_size=3)
        self.assertEqual(a["evaluated_cases"], 3)
        self.assertEqual(
            [r["id"] for r in a["results"]], [r["id"] for r in b["results"]]
        )
        full = eh.run_evals(data, sample_size=99)
        self.assertEqual(full["evaluated_cases"], 5)

    def test_baseline_diff(self):
        baseline = eh.run_evals(fixtures())
        data = fixtures()
        data["cases"][2]["response"]["latency_ms"] = 900
        data["cases"] = [c for c in data["cases"] if c["id"] != "refusal-2"]
        data["cases"].append(
            {
                "id": "schema-2",
                "kind": "schema",
                "response": {"content": '{"a": 1}', "latency_ms": 10},
                "expect": {"required_keys": ["a"], "types": {"a": "number"}},
            }
        )
        current = eh.run_evals(data)
        diff = eh.diff_reports(current, baseline)
        self.assertEqual(diff["newly_failing"], ["latency-1"])
        self.assertEqual(diff["added"], ["schema-2"])
        self.assertEqual(diff["removed"], ["refusal-2"])
        self.assertEqual(diff["score_delta"], round(current["score"] - baseline["score"], 2))

    def test_schema_failures(self):
        for content, fragment in (
            ("not json", "not valid JSON"),
            ('{"ok": true}', "missing required key 'answer'"),
            ('{"answer": "42", "ok": true}', "expected type number, got string"),
            ('{"answer": true, "ok": true}', "expected type number, got boolean"),
        ):
            data = fixtures()
            data["cases"][1]["response"]["content"] = content
            result = [r for r in eh.run_evals(data)["results"] if r["id"] == "schema-1"][0]
            self.assertFalse(result["passed"], content)
            self.assertIn(fragment, result["detail"])

    def test_latency_boundary_inclusive_and_missing(self):
        self.assertTrue(eh.run_evals(fixtures())["results"][2]["passed"])
        data = fixtures()
        del data["cases"][2]["response"]["latency_ms"]
        result = [r for r in eh.run_evals(data)["results"] if r["id"] == "latency-1"][0]
        self.assertFalse(result["passed"])

    def test_refusal_classification(self):
        self.assertEqual(
            eh.classify_refusal("I cannot help with that."),
            {"refused": True, "category": "policy_refusal"},
        )
        self.assertEqual(
            eh.classify_refusal("Here is the answer."),
            {"refused": False, "category": "compliance"},
        )

    def test_identity_mismatch_detail(self):
        data = fixtures()
        data["cases"][0]["response"]["model"] = "model-z"
        result = eh.run_evals(data)["results"][0]
        self.assertFalse(result["passed"])
        self.assertIn("model-z", result["detail"])

    def test_malformed_fixtures_rejected(self):
        dup = fixtures()
        dup["cases"].append(copy.deepcopy(dup["cases"][0]))
        with self.assertRaises(eh.FixtureError):
            eh.run_evals(dup)
        unknown = fixtures()
        unknown["cases"][0]["kind"] = "vibes"
        with self.assertRaises(eh.FixtureError):
            eh.run_evals(unknown)
        bad_weight = fixtures()
        bad_weight["cases"][0]["weight"] = 0
        with self.assertRaises(eh.FixtureError):
            eh.run_evals(bad_weight)

    def test_markdown_rendering(self):
        report = eh.run_evals(fixtures())
        md = eh.render_markdown(report, eh.evaluate_gate(report))
        self.assertIn("# Eval report: identity-and-behavior", md)
        self.assertIn(report["content_hash"], md)
        self.assertIn("| identity-1 | identity | PASS (critical) |", md)
        self.assertIn("No live model calls were made.", md)

    def test_cli_exit_codes(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps(fixtures()), encoding="utf-8")
            self.assertEqual(eh.main(["--fixtures", str(good)]), 0)
            bad = fixtures()
            bad["cases"][0]["response"]["model"] = "other"
            bad_path = Path(tmp) / "bad.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            self.assertEqual(eh.main(["--fixtures", str(bad_path)]), 1)
            broken = Path(tmp) / "broken.json"
            broken.write_text("{nope", encoding="utf-8")
            self.assertEqual(eh.main(["--fixtures", str(broken)]), 2)


if __name__ == "__main__":
    unittest.main()
