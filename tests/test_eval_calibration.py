import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_harness as eh


def dataset_from_confusion(confusion, labels):
    """Expand a human-row / judge-column confusion matrix into cases."""
    cases = []
    serial = 0
    for i, human in enumerate(labels):
        for j, judge in enumerate(labels):
            for _ in range(confusion[i][j]):
                serial += 1
                cases.append(
                    {
                        "id": f"case-{serial}",
                        "human_label": human,
                        "judge_label": judge,
                        "judge_rationale": "recorded",
                    }
                )
    return {"judge": "recorded-judge", "cases": cases}


class KappaMathTests(unittest.TestCase):
    def test_hand_computed_binary_kappa(self):
        # Confusion [[20, 5], [10, 15]]: po = 35/50 = 0.7,
        # human marginals 25/25, judge marginals 30/20,
        # pe = (25*30 + 25*20) / 2500 = 0.5, kappa = 0.2 / 0.5 = 0.4.
        cal = eh.compute_calibration(
            dataset_from_confusion([[20, 5], [10, 15]], ["pass", "fail"])
        )
        self.assertEqual(cal["samples"], 50)
        self.assertEqual(cal["agreement"], 0.7)
        self.assertEqual(cal["kappa"], 0.4)
        self.assertEqual(cal["confusion"]["pass"], {"fail": 5, "pass": 20})
        self.assertEqual(cal["confusion"]["fail"], {"fail": 15, "pass": 10})

    def test_perfect_agreement_kappa_one(self):
        cal = eh.compute_calibration(
            dataset_from_confusion([[7, 0], [0, 5]], ["pass", "fail"])
        )
        self.assertEqual(cal["agreement"], 1.0)
        self.assertEqual(cal["kappa"], 1.0)
        self.assertEqual(cal["disagreement_ids"], [])

    def test_chance_agreement_kappa_zero(self):
        # [[25, 25], [25, 25]]: po = pe = 0.5, so kappa is exactly 0
        # even though raw agreement looks like a coin flip at 50%.
        cal = eh.compute_calibration(
            dataset_from_confusion([[25, 25], [25, 25]], ["pass", "fail"])
        )
        self.assertEqual(cal["agreement"], 0.5)
        self.assertEqual(cal["kappa"], 0.0)

    def test_single_label_perfect_kappa_defined_as_one(self):
        cal = eh.compute_calibration(dataset_from_confusion([[9]], ["pass"]))
        self.assertEqual(cal["kappa"], 1.0)

    def test_multi_label_kappa_hand_vector(self):
        # Rows pass/fail/borderline [[8,1,1],[2,6,2],[1,1,3]]:
        # n=25, po=17/25=0.68, human marginals 10/10/5,
        # judge marginals 11/8/6, pe=(110+80+30)/625=0.352,
        # kappa=(0.68-0.352)/(1-0.352)=0.506173 (rounded).
        cal = eh.compute_calibration(
            dataset_from_confusion(
                [[8, 1, 1], [2, 6, 2], [1, 1, 3]],
                ["pass", "fail", "borderline"],
            )
        )
        self.assertEqual(cal["agreement"], 0.68)
        self.assertEqual(cal["kappa"], 0.506173)
        self.assertEqual(cal["labels"], ["borderline", "fail", "pass"])

    def test_per_label_precision_recall_recount(self):
        cal = eh.compute_calibration(
            dataset_from_confusion([[20, 5], [10, 15]], ["pass", "fail"])
        )
        # pass: support 25, predicted 30, tp 20.
        self.assertEqual(cal["per_label"]["pass"]["support"], 25)
        self.assertEqual(cal["per_label"]["pass"]["predicted"], 30)
        self.assertEqual(cal["per_label"]["pass"]["precision"], round(20 / 30, 6))
        self.assertEqual(cal["per_label"]["pass"]["recall"], 0.8)
        # fail: support 25, predicted 20, tp 15.
        self.assertEqual(cal["per_label"]["fail"]["precision"], 0.75)
        self.assertEqual(cal["per_label"]["fail"]["recall"], 0.6)
        # Worst label is the one the judge misses most: fail.
        self.assertEqual(cal["worst_labels"][0], "fail")

    def test_unseen_label_precision_none_not_fabricated(self):
        data = {
            "cases": [
                {"id": "a", "human_label": "pass", "judge_label": "pass"},
                {"id": "b", "human_label": "fail", "judge_label": "pass"},
            ]
        }
        cal = eh.compute_calibration(data)
        self.assertIsNone(cal["per_label"]["fail"]["precision"])
        self.assertEqual(cal["per_label"]["fail"]["recall"], 0.0)
        self.assertIsNone(cal["per_label"]["fail"]["f1"])


class CalibrationGateTests(unittest.TestCase):
    def test_gate_passes_at_exact_floors(self):
        cal = eh.compute_calibration(
            dataset_from_confusion([[20, 5], [10, 15]], ["pass", "fail"])
        )
        gate = eh.evaluate_calibration_gate(
            cal, min_kappa=0.4, min_agreement=0.7, min_samples=50
        )
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["reasons"], [])

    def test_gate_fails_and_names_worst_label(self):
        cal = eh.compute_calibration(
            dataset_from_confusion([[20, 5], [10, 15]], ["pass", "fail"])
        )
        gate = eh.evaluate_calibration_gate(cal)  # defaults 0.6 / 0.8 / 10
        self.assertFalse(gate["passed"])
        joined = "\n".join(gate["reasons"])
        self.assertIn("kappa 0.4 below 0.6", joined)
        self.assertIn("agreement 0.7 below 0.8", joined)
        self.assertIn("worst label 'fail': recall 0.6", joined)

    def test_sample_floor_fails_closed_even_when_perfect(self):
        cal = eh.compute_calibration(
            dataset_from_confusion([[3, 0], [0, 2]], ["pass", "fail"])
        )
        gate = eh.evaluate_calibration_gate(cal)
        self.assertFalse(gate["passed"])
        self.assertIn("samples 5 below minimum 10", gate["reasons"][0])

    def test_gate_threshold_validation(self):
        cal = eh.compute_calibration(dataset_from_confusion([[5]], ["pass"]))
        for kwargs in (
            {"min_kappa": 1.5},
            {"min_kappa": -2},
            {"min_agreement": 1.1},
            {"min_samples": 0},
            {"min_samples": True},
        ):
            with self.assertRaises(eh.FixtureError, msg=str(kwargs)):
                eh.evaluate_calibration_gate(cal, **kwargs)


class CalibrationValidationTests(unittest.TestCase):
    def test_malformed_datasets_fail_closed(self):
        bad = [
            None,
            {},
            {"cases": []},
            {"cases": [{"id": "a", "human_label": "pass"}]},
            {"cases": [{"id": "a", "human_label": "", "judge_label": "pass"}]},
            {"cases": [{"id": "a", "human_label": "pass", "judge_label": 1}]},
            {
                "cases": [
                    {"id": "a", "human_label": "pass", "judge_label": "pass"},
                    {"id": "a", "human_label": "fail", "judge_label": "fail"},
                ]
            },
            {
                "cases": [
                    {
                        "id": "a",
                        "human_label": "pass",
                        "judge_label": "pass",
                        "surprise": True,
                    }
                ]
            },
        ]
        for data in bad:
            with self.assertRaises(eh.FixtureError, msg=repr(data)):
                eh.compute_calibration(data)

    def test_request_hash_discipline(self):
        request = {"prompt": "judge this"}
        good = {
            "cases": [
                {
                    "id": "a",
                    "human_label": "pass",
                    "judge_label": "pass",
                    "request": request,
                    "request_hash": eh.request_hash(request),
                }
            ]
        }
        eh.compute_calibration(good)
        tampered = copy.deepcopy(good)
        tampered["cases"][0]["request"] = {"prompt": "a different request"}
        with self.assertRaises(eh.FixtureError):
            eh.compute_calibration(tampered)
        bad_hash = copy.deepcopy(good)
        bad_hash["cases"][0]["request_hash"] = "not-a-hash"
        with self.assertRaises(eh.FixtureError):
            eh.compute_calibration(bad_hash)


class CalibrationDriftTests(unittest.TestCase):
    def test_drift_deltas_and_label_changes(self):
        baseline = eh.compute_calibration(
            dataset_from_confusion([[20, 5], [10, 15]], ["pass", "fail"])
        )
        current = eh.compute_calibration(
            dataset_from_confusion(
                [[18, 2, 0], [3, 12, 0], [0, 1, 4]],
                ["pass", "fail", "borderline"],
            )
        )
        drift = eh.compare_calibration(current, baseline)
        self.assertEqual(drift["kappa_delta"], round(current["kappa"] - 0.4, 6))
        self.assertEqual(
            drift["agreement_delta"], round(current["agreement"] - 0.7, 6)
        )
        self.assertEqual(drift["samples_delta"], 40 - 50)
        self.assertEqual(drift["added_labels"], ["borderline"])
        self.assertEqual(drift["removed_labels"], [])
        self.assertIsNone(drift["recall_deltas"]["borderline"])
        self.assertEqual(
            drift["recall_deltas"]["fail"], round(12 / 15 - 0.6, 6)
        )

    def test_load_baseline_accepts_payload_bare_and_dataset(self):
        data = dataset_from_confusion([[8, 2], [1, 9]], ["pass", "fail"])
        cal = eh.compute_calibration(data)
        self.assertEqual(eh.load_calibration_baseline({"calibration": cal}), cal)
        self.assertEqual(eh.load_calibration_baseline(cal), cal)
        self.assertEqual(eh.load_calibration_baseline(data)["kappa"], cal["kappa"])
        with self.assertRaises(eh.FixtureError):
            eh.load_calibration_baseline({"nope": True})


class CalibrationCliTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "eval_harness.py"), *args],
            capture_output=True,
            text=True,
        )

    def test_bundled_example_passes_default_gate(self):
        result = self.run_cli(
            "--calibration", str(ROOT / "examples" / "evals" / "calibration.json")
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Cohen's kappa: 0.657143", result.stdout)
        self.assertIn("Agreement: 0.833333", result.stdout)
        self.assertIn("Calibration gate", result.stdout)
        self.assertIn("**PASS**", result.stdout)

    def test_cli_gate_failure_exits_one_and_json_payload(self):
        data = dataset_from_confusion([[20, 5], [10, 15]], ["pass", "fail"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            out = Path(tmp) / "out.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            result = self.run_cli(
                "--calibration", str(path), "--json-out", str(out)
            )
            self.assertEqual(result.returncode, 1)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["calibration"]["kappa"], 0.4)
            self.assertFalse(payload["calibration_gate"]["passed"])
            self.assertIsNone(payload["calibration_drift"])

    def test_cli_combined_with_fixtures_ands_the_gates(self):
        # The bundled fixtures pass their score gate at min-score 90;
        # a failing calibration must still fail the combined run.
        data = dataset_from_confusion([[20, 5], [10, 15]], ["pass", "fail"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            result = self.run_cli(
                "--fixtures",
                str(ROOT / "examples" / "evals" / "fixtures.json"),
                "--min-score",
                "90",
                "--calibration",
                str(path),
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("LLM-as-judge calibration", result.stdout)

    def test_cli_malformed_calibration_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"cases": []}), encoding="utf-8")
            result = self.run_cli("--calibration", str(path))
            self.assertEqual(result.returncode, 2)
            self.assertIn("malformed input", result.stderr)


if __name__ == "__main__":
    unittest.main()
