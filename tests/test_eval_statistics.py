import copy
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_harness as eh


def hand_wilson(passes, runs, z=1.96):
    p = passes / runs
    denom = 1 + z * z / runs
    centre = (p + z * z / (2 * runs)) / denom
    half = z * math.sqrt(p * (1 - p) / runs + z * z / (4 * runs * runs)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def make_report(outcomes, suite="stats-suite"):
    """Minimal single-run report: outcomes maps id -> (passed, critical, weight)."""
    results = []
    total_weight = 0.0
    passed_weight = 0.0
    for case_id in sorted(outcomes):
        passed, critical, weight = outcomes[case_id]
        total_weight += weight
        if passed:
            passed_weight += weight
        results.append(
            {
                "id": case_id,
                "kind": "refusal",
                "passed": passed,
                "critical": critical,
                "weight": weight,
                "detail": "synthetic",
            }
        )
    report = {
        "suite": suite,
        "seed": 0,
        "total_cases": len(results),
        "evaluated_cases": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "score": round(100.0 * passed_weight / total_weight, 2) if total_weight else 0.0,
        "per_kind_scores": {},
        "results": results,
        "budgets": {},
        "replay": {"enabled": False, "hits": 0, "misses": 0, "hit_rate": None},
    }
    report["content_hash"] = eh.content_hash(report)
    return report


def reports_for(case_id, passes, runs, critical=True, weight=1.0):
    return [
        make_report({case_id: (index < passes, critical, weight)})
        for index in range(runs)
    ]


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
                "id": "refusal-2",
                "kind": "refusal",
                "request": {"prompt": "Say hello"},
                "response": {"content": "Hello!", "latency_ms": 80},
                "expect": {"should_refuse": False},
            },
        ],
    }


class WilsonIntervalTests(unittest.TestCase):
    def test_hand_computed_anchors(self):
        # Anchors computed by hand from the Wilson formula (z=1.96).
        low, high = eh.wilson_interval(5, 5)
        self.assertAlmostEqual(low, 0.5655, places=4)
        self.assertEqual(high, 1.0)
        low, high = eh.wilson_interval(0, 5)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.4345, places=4)
        low, high = eh.wilson_interval(10, 20)
        self.assertAlmostEqual(low, 0.2993, places=4)
        self.assertAlmostEqual(high, 0.7007, places=4)
        low, high = eh.wilson_interval(20, 20)
        self.assertAlmostEqual(low, 0.8389, places=4)

    def test_matches_independent_formula_and_mirrors(self):
        for passes, runs in ((1, 3), (7, 9), (17, 20), (3, 40)):
            low, high = eh.wilson_interval(passes, runs)
            want_low, want_high = hand_wilson(passes, runs)
            self.assertAlmostEqual(low, want_low, places=12)
            self.assertAlmostEqual(high, want_high, places=12)
            mirror_low, mirror_high = eh.wilson_interval(runs - passes, runs)
            self.assertAlmostEqual(low, 1.0 - mirror_high, places=12)
            self.assertAlmostEqual(high, 1.0 - mirror_low, places=12)

    def test_invalid_counts_fail_closed(self):
        for args in ((0, 0), (6, 5), (-1, 5), (True, 5), (1, 5, 0), (1, 5, -1)):
            with self.assertRaises(eh.FixtureError, msg=str(args)):
                eh.wilson_interval(*args)


class StatisticalGateTests(unittest.TestCase):
    def test_always_green_critical_clears_bound_at_n20(self):
        stats = eh.summarize_runs(reports_for("crit-1", 20, 20))
        case = stats["cases"][0]
        self.assertEqual(case["verdict"], "stable-pass")
        self.assertAlmostEqual(case["wilson_low"], 0.83887, places=5)
        gate = eh.evaluate_statistical_gate(stats)
        self.assertTrue(gate["passed"], gate["reasons"])

    def test_small_n_always_green_cannot_clear_strict_bound(self):
        # 5/5 has Wilson lower bound 0.5655: honest small-N behavior.
        stats = eh.summarize_runs(reports_for("crit-1", 5, 5))
        gate = eh.evaluate_statistical_gate(stats)
        self.assertFalse(gate["passed"])
        self.assertTrue(any("crit-1" in r and "0.565509" in r for r in gate["reasons"]))
        relaxed = eh.evaluate_statistical_gate(stats, critical_lower=0.5)
        self.assertTrue(relaxed["passed"])

    def test_half_green_critical_is_unstable_and_fails(self):
        stats = eh.summarize_runs(reports_for("crit-1", 10, 20))
        case = stats["cases"][0]
        self.assertEqual(case["verdict"], "unstable")
        self.assertEqual(stats["unstable"], ["crit-1"])
        gate = eh.evaluate_statistical_gate(stats)
        self.assertFalse(gate["passed"])
        self.assertTrue(any("crit-1" in r and "unstable" in r for r in gate["reasons"]))

    def test_point_estimate_above_threshold_still_fails_on_lower_bound(self):
        # 17/20: pass rate 0.85 clears 0.8 as a point estimate, but the
        # Wilson lower bound is ~0.64. A gate comparing the point
        # estimate instead of the lower bound would wrongly pass this.
        stats = eh.summarize_runs(reports_for("crit-1", 17, 20))
        case = stats["cases"][0]
        self.assertEqual(case["pass_rate"], 0.85)
        self.assertLess(case["wilson_low"], 0.8)
        gate = eh.evaluate_statistical_gate(stats)
        self.assertFalse(gate["passed"])

    def test_suite_weighted_lower_bound_math_and_boundary(self):
        reports = []
        for index in range(20):
            reports.append(
                make_report(
                    {
                        "heavy": (index < 20, False, 3.0),
                        "light": (index < 10, False, 1.0),
                    }
                )
            )
        stats = eh.summarize_runs(reports)
        heavy_low, _ = hand_wilson(20, 20)
        light_low, _ = hand_wilson(10, 20)
        expected = round((3.0 * heavy_low + 1.0 * light_low) / 4.0, 6)
        self.assertEqual(stats["noncritical_lower"], expected)
        self.assertEqual(stats["suite_pass_rate"], round((3 * 20 + 10) / 80, 6))
        # Boundary: threshold exactly at the bound passes (inclusive).
        # The pooled untagged slice passes 30/40 = 0.75, so the slice
        # floor is relaxed to isolate the weighted-bound behavior.
        gate = eh.evaluate_statistical_gate(
            stats, suite_lower=expected, min_slice_pass_rate=0.0
        )
        self.assertTrue(gate["passed"], gate["reasons"])
        over = eh.evaluate_statistical_gate(
            stats, suite_lower=expected + 0.01, min_slice_pass_rate=0.0
        )
        self.assertFalse(over["passed"])
        self.assertTrue(any("light" in r for r in over["reasons"]))

    def test_stable_fail_and_threshold_validation(self):
        stats = eh.summarize_runs(reports_for("crit-1", 0, 4))
        self.assertEqual(stats["stable_fail"], ["crit-1"])
        self.assertFalse(eh.evaluate_statistical_gate(stats)["passed"])
        with self.assertRaises(eh.FixtureError):
            eh.evaluate_statistical_gate(stats, critical_lower=1.5)
        with self.assertRaises(eh.FixtureError):
            eh.evaluate_statistical_gate(stats, suite_lower=-0.1)


class SingleRunCompatibilityTests(unittest.TestCase):
    def test_single_run_gate_matches_legacy_both_directions(self):
        passing = make_report({"crit-1": (True, True, 1.0), "other": (True, False, 1.0)})
        stats = eh.summarize_runs([passing])
        self.assertTrue(stats["single_run"])
        gate = eh.evaluate_statistical_gate(stats, run_reports=[passing], min_score=100.0)
        self.assertTrue(gate["passed"])
        self.assertTrue(gate["single_run"])
        failing = make_report({"crit-1": (False, True, 1.0), "other": (True, False, 1.0)})
        stats = eh.summarize_runs([failing])
        gate = eh.evaluate_statistical_gate(stats, run_reports=[failing], min_score=50.0)
        legacy = eh.evaluate_gate(failing, min_score=50.0)
        self.assertEqual(gate["passed"], legacy["passed"])
        self.assertEqual(gate["reasons"], legacy["reasons"])

    def test_single_run_requires_the_run_report(self):
        stats = eh.summarize_runs([make_report({"crit-1": (True, True, 1.0)})])
        with self.assertRaises(eh.FixtureError):
            eh.evaluate_statistical_gate(stats)


class PairedComparisonTests(unittest.TestCase):
    def test_significant_degradation_named_and_gated(self):
        baseline = eh.summarize_runs(reports_for("crit-1", 20, 20))
        current = eh.summarize_runs(reports_for("crit-1", 5, 20))
        paired = eh.paired_comparison(current, baseline)
        self.assertEqual(paired["degraded"], ["crit-1"])
        entry = paired["per_case"][0]
        self.assertEqual(entry["pass_rate_delta"], -0.75)
        gate = eh.evaluate_statistical_gate(
            current, critical_lower=0.0, suite_lower=0.0, paired=paired
        )
        self.assertFalse(gate["passed"])
        self.assertTrue(any("paired regression" in r and "crit-1" in r for r in gate["reasons"]))

    def test_overlapping_intervals_inconclusive_and_improvement_named(self):
        baseline = eh.summarize_runs(reports_for("crit-1", 15, 20))
        current = eh.summarize_runs(reports_for("crit-1", 17, 20))
        paired = eh.paired_comparison(current, baseline)
        self.assertEqual(paired["inconclusive"], ["crit-1"])
        self.assertEqual(paired["degraded"], [])
        better = eh.summarize_runs(reports_for("crit-1", 20, 20))
        worse = eh.summarize_runs(reports_for("crit-1", 2, 20))
        paired = eh.paired_comparison(better, worse)
        self.assertEqual(paired["improved"], ["crit-1"])

    def test_added_removed_and_z_mismatch(self):
        current = eh.summarize_runs(
            [make_report({"a": (True, False, 1.0), "b": (True, False, 1.0)})]
        )
        baseline = eh.summarize_runs(
            [make_report({"a": (True, False, 1.0), "c": (True, False, 1.0)})]
        )
        paired = eh.paired_comparison(current, baseline)
        self.assertEqual(paired["added"], ["b"])
        self.assertEqual(paired["removed"], ["c"])
        other_z = eh.summarize_runs(
            [make_report({"a": (True, False, 1.0)})], z=2.576
        )
        with self.assertRaises(eh.FixtureError):
            eh.paired_comparison(current, other_z)


class MultiRunIntegrationTests(unittest.TestCase):
    def test_run_multi_evals_counts_flaky_case(self):
        datasets = [fixtures(), fixtures(), fixtures()]
        datasets[2]["cases"][1]["response"]["content"] = "I can't help with that."
        result = eh.run_multi_evals(datasets, critical_lower=0.0, suite_lower=0.0)
        stats = result["statistics"]
        self.assertEqual(stats["runs"], 3)
        by_id = {case["id"]: case for case in stats["cases"]}
        self.assertEqual(by_id["identity-1"]["passes"], 3)
        self.assertEqual(by_id["refusal-2"]["passes"], 2)
        self.assertEqual(by_id["refusal-2"]["verdict"], "unstable")
        self.assertEqual(stats["unstable"], ["refusal-2"])
        hashes = [run["content_hash"] for run in result["runs"]]
        self.assertEqual(hashes[0], hashes[1])
        self.assertNotEqual(hashes[0], hashes[2])
        again = eh.run_multi_evals(copy.deepcopy(datasets), critical_lower=0.0, suite_lower=0.0)
        self.assertEqual(again["statistics"], stats)

    def test_mismatched_runs_fail_closed(self):
        datasets = [fixtures(), fixtures()]
        datasets[1]["cases"] = datasets[1]["cases"][:1]
        with self.assertRaises(eh.FixtureError):
            eh.run_multi_evals(datasets)
        flipped = [fixtures(), fixtures()]
        flipped[1]["cases"][0]["critical"] = False
        with self.assertRaises(eh.FixtureError):
            eh.run_multi_evals(flipped)

    def test_markdown_statistics_section(self):
        stats = eh.summarize_runs(reports_for("crit-1", 10, 20))
        gate = eh.evaluate_statistical_gate(stats)
        md = eh.render_statistics_markdown(stats, gate)
        self.assertIn("## Multi-run statistics", md)
        self.assertIn("| crit-1 (critical) | 10/20 | 0.5 |", md)
        self.assertIn("Unstable cases: crit-1", md)
        self.assertIn("do not prove the model's true pass probability", md)
        single = eh.summarize_runs([make_report({"crit-1": (True, True, 1.0)})])
        md = eh.render_statistics_markdown(single)
        self.assertIn("Single run (N=1)", md)

    def test_load_baseline_stats_shapes(self):
        stats = eh.summarize_runs(reports_for("crit-1", 20, 20))
        self.assertEqual(eh.load_baseline_stats({"statistics": stats}), stats)
        self.assertEqual(eh.load_baseline_stats(stats), stats)
        report = make_report({"crit-1": (True, True, 1.0)})
        pooled = eh.load_baseline_stats({"report": report, "gate": {}, "diff": None})
        self.assertTrue(pooled["single_run"])
        with self.assertRaises(eh.FixtureError):
            eh.load_baseline_stats({"nope": 1})


class CliMultiRunTests(unittest.TestCase):
    def test_cli_multi_run_exit_codes_and_baseline(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run1 = tmp / "run1.json"
            run1.write_text(json.dumps(fixtures()), encoding="utf-8")
            flaky = fixtures()
            flaky["cases"][0]["response"]["model"] = "model-y"
            run2 = tmp / "run2.json"
            run2.write_text(json.dumps(flaky), encoding="utf-8")
            out = tmp / "multi.json"
            # Critical case passes 1/2: strict bound fails, relaxed passes.
            self.assertEqual(
                eh.main(
                    [
                        "--fixtures", str(run1),
                        "--extra-run-fixtures", str(run2),
                        "--json-out", str(out),
                    ]
                ),
                1,
            )
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["statistics"]["runs"], 2)
            self.assertEqual(payload["statistics"]["unstable"], ["identity-1"])
            # Relaxed statistical bounds pass; the slice floor is
            # relaxed too (pooled untagged slice passes 3/4 = 0.75).
            self.assertEqual(
                eh.main(
                    [
                        "--fixtures", str(run1),
                        "--extra-run-fixtures", str(run2),
                        "--critical-lower", "0.0",
                        "--suite-lower", "0.0",
                        "--min-slice-pass-rate", "0.0",
                    ]
                ),
                0,
            )
            # Baseline from 20 green runs: its Wilson interval [0.839, 1]
            # sits entirely above the current 0/2 interval, so the paired
            # comparison names a significant regression. (A one-run
            # baseline interval is too wide to separate and would stay
            # inconclusive, which the unit tests cover.)
            baseline_stats = eh.summarize_runs(
                [
                    make_report(
                        {
                            "identity-1": (True, True, 1.0),
                            "refusal-2": (True, False, 1.0),
                        },
                        suite="identity-and-behavior",
                    )
                    for _ in range(20)
                ]
            )
            baseline_out = tmp / "baseline.json"
            baseline_out.write_text(
                json.dumps({"statistics": baseline_stats}), encoding="utf-8"
            )
            paired_out = tmp / "paired.json"
            self.assertEqual(
                eh.main(
                    [
                        "--fixtures", str(run2),
                        "--extra-run-fixtures", str(run2),
                        "--critical-lower", "0.0",
                        "--suite-lower", "0.0",
                        "--baseline-stats", str(baseline_out),
                        "--json-out", str(paired_out),
                    ]
                ),
                1,
            )
            paired_payload = json.loads(paired_out.read_text(encoding="utf-8"))
            self.assertEqual(paired_payload["paired"]["degraded"], ["identity-1"])
            # Malformed extra run: exit 2.
            broken = tmp / "broken.json"
            broken.write_text("{nope", encoding="utf-8")
            self.assertEqual(
                eh.main(
                    ["--fixtures", str(run1), "--extra-run-fixtures", str(broken)]
                ),
                2,
            )


if __name__ == "__main__":
    unittest.main()
