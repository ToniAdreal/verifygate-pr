import copy
import json
import math
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_harness as eh


_OMIT = object()


def make_case(case_id, passed, tags=_OMIT):
    case = {
        "id": case_id,
        "kind": "identity",
        "request": {"prompt": f"case {case_id}"},
        "response": {"model": "model-x" if passed else "model-y", "content": "x"},
        "expect": {"model": "model-x"},
    }
    if tags is not _OMIT:
        case["tags"] = tags
    return case


def dataset(cases, suite="slice-suite"):
    return {"suite": suite, "seed": 7, "cases": cases}


def hand_wilson(passes, runs, z=1.96):
    p = passes / runs
    denom = 1 + z * z / runs
    centre = (p + z * z / (2 * runs)) / denom
    half = z * math.sqrt(p * (1 - p) / runs + z * z / (4 * runs * runs)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


class SliceMetricsTests(unittest.TestCase):
    def test_slice_counts_recomputed_independently(self):
        cases = [
            make_case("a", True, ["core", "safety"]),
            make_case("b", False, ["core"]),
            make_case("c", True, ["safety"]),
            make_case("d", True),
            make_case("e", False, []),
            make_case("f", True, ["core", "core", " safety "]),
        ]
        report = eh.run_evals(dataset(cases))
        # Independent recount straight from the fixture definition.
        totals = Counter()
        passed = Counter()
        members = defaultdict(list)
        for case in cases:
            tags = sorted({t.strip() for t in case.get("tags") or []}) or ["untagged"]
            ok = case["response"]["model"] == "model-x"
            for tag in tags:
                totals[tag] += 1
                passed[tag] += 1 if ok else 0
                members[tag].append(case["id"])
        slices = report["slices"]["slices"]
        self.assertEqual(sorted(slices), sorted(totals))
        for name in totals:
            entry = slices[name]
            self.assertEqual(entry["n"], totals[name], name)
            self.assertEqual(entry["passed"], passed[name], name)
            self.assertEqual(entry["failed"], totals[name] - passed[name], name)
            self.assertEqual(
                entry["pass_rate"], round(passed[name] / totals[name], 6), name
            )
            low, high = hand_wilson(passed[name], totals[name])
            self.assertEqual(entry["wilson_low"], round(low, 6), name)
            self.assertEqual(entry["wilson_high"], round(high, 6), name)
            self.assertEqual(entry["case_ids"], sorted(members[name]), name)
        # core: a,c? no -- a pass, b fail, f pass = 2/3; safety 3/3.
        self.assertEqual(slices["core"]["pass_rate"], round(2 / 3, 6))
        self.assertEqual(report["slices"]["worst_slice"], "untagged")

    def test_untagged_grouping_missing_and_empty(self):
        report = eh.run_evals(
            dataset(
                [
                    make_case("x", True),
                    make_case("y", False, []),
                    make_case("z", True, ["core"]),
                ]
            )
        )
        untagged = report["slices"]["slices"]["untagged"]
        self.assertEqual(untagged["n"], 2)
        self.assertEqual(untagged["passed"], 1)
        self.assertEqual(untagged["case_ids"], ["x", "y"])
        by_id = {r["id"]: r for r in report["results"]}
        self.assertEqual(by_id["x"]["tags"], [])
        self.assertEqual(by_id["y"]["tags"], [])
        self.assertEqual(by_id["z"]["tags"], ["core"])

    def test_tags_normalized_deduped_sorted_and_hash_stable(self):
        first = eh.run_evals(
            dataset([make_case("a", True, [" safety ", "core", "safety"])])
        )
        second = eh.run_evals(
            dataset([make_case("a", True, ["core", "safety"])])
        )
        self.assertEqual(first["results"][0]["tags"], ["core", "safety"])
        self.assertEqual(first, second)
        self.assertEqual(first["content_hash"], second["content_hash"])

    def test_malformed_tags_fail_closed(self):
        bad_tags = (
            "core",
            {"core": True},
            None,
            [1],
            [None],
            [""],
            ["   "],
            ["core", 2],
            ["untagged"],
        )
        for tags in bad_tags:
            with self.subTest(tags=tags):
                with self.assertRaises(eh.FixtureError):
                    eh.run_evals(dataset([make_case("a", True, tags)]))


class WorstSliceGateTests(unittest.TestCase):
    def test_aggregate_passes_but_worst_slice_fails(self):
        cases = [make_case(f"core-{i}", True, ["core"]) for i in range(17)]
        cases += [
            make_case("refusal-1", True, ["refusal"]),
            make_case("refusal-2", False, ["refusal"]),
            make_case("refusal-3", False, ["refusal"]),
        ]
        report = eh.run_evals(dataset(cases))
        self.assertEqual(report["score"], 90.0)  # aggregate clears 90
        gate = eh.evaluate_gate(report, min_score=90.0)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["slice_gate"]["failing"], ["refusal"])
        self.assertEqual(gate["slice_gate"]["worst_slice"], "refusal")
        self.assertTrue(
            any(
                "worst-slice gate" in r and "'refusal'" in r and "1/3" in r
                for r in gate["reasons"]
            ),
            gate["reasons"],
        )
        # Relaxing the slice floor below 1/3 lets the same run pass.
        relaxed = eh.evaluate_gate(
            report, min_score=90.0, min_slice_pass_rate=0.3
        )
        self.assertTrue(relaxed["passed"], relaxed["reasons"])

    def test_small_sample_slice_reported_not_adjudicated(self):
        cases = [make_case(f"core-{i}", True, ["core"]) for i in range(10)]
        cases += [
            make_case("tiny-1", False, ["tiny"]),
            make_case("tiny-2", False, ["tiny"]),
        ]
        report = eh.run_evals(dataset(cases))
        gate = eh.evaluate_gate(report, min_score=80.0)
        self.assertTrue(gate["passed"], gate["reasons"])
        self.assertEqual(
            gate["slice_gate"]["insufficient"],
            [{"slice": "tiny", "n": 2, "pass_rate": 0.0}],
        )
        self.assertEqual(gate["slice_gate"]["adjudicated"], ["core"])
        md = eh.render_markdown(report, gate)
        self.assertIn("slice 'tiny' not adjudicated", md)
        self.assertIn("| tiny | 0/2 | 0.0 |", md)

    def test_exact_boundary_passes_and_exact_sample_floor_adjudicates(self):
        cases = [make_case(f"s-{i}", i < 4, ["slice"]) for i in range(5)]
        report = eh.run_evals(dataset(cases))  # slice pass rate exactly 0.8
        gate = eh.evaluate_gate(report, min_score=80.0)
        self.assertTrue(gate["passed"], gate["reasons"])
        self.assertEqual(gate["slice_gate"]["adjudicated"], ["slice"])
        # n == min_samples is adjudicated: 2/3 < 0.8 fails.
        cases = [make_case(f"t-{i}", i < 2, ["slice"]) for i in range(3)]
        gate = eh.evaluate_gate(eh.run_evals(dataset(cases)), min_score=0.0)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["slice_gate"]["failing"], ["slice"])

    def test_slice_threshold_validation(self):
        metrics = eh.compute_slice_metrics(
            [{"id": "a", "passed": True, "tags": ["core"]}]
        )
        for kwargs in (
            {"min_pass_rate": 1.5},
            {"min_pass_rate": -0.1},
            {"min_pass_rate": "0.8"},
            {"min_samples": 0},
            {"min_samples": True},
            {"min_samples": 2.5},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(eh.FixtureError):
                    eh.evaluate_slice_gate(metrics, **kwargs)

    def test_gate_recomputes_slices_ignoring_tampered_block(self):
        cases = [make_case(f"core-{i}", True, ["core"]) for i in range(10)]
        cases += [make_case(f"bad-{i}", False, ["broken"]) for i in range(3)]
        report = eh.run_evals(dataset(cases))
        tampered = copy.deepcopy(report)
        tampered["slices"] = {"z": 1.96, "slices": {}, "worst_slice": None}
        gate = eh.evaluate_gate(tampered, min_score=0.0)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["slice_gate"]["failing"], ["broken"])


class SliceDriftTests(unittest.TestCase):
    def test_baseline_slice_drift_numbers(self):
        baseline = eh.run_evals(
            dataset(
                [
                    make_case("a", True, ["core"]),
                    make_case("b", True, ["core"]),
                    make_case("c", False, ["legacy"]),
                    make_case("d", True, ["legacy"]),
                ]
            )
        )
        current = eh.run_evals(
            dataset(
                [
                    make_case("a", True, ["core"]),
                    make_case("b", False, ["core"]),
                    make_case("c", True, ["core"]),
                    make_case("d", True, ["new-slice"]),
                ]
            )
        )
        drift = eh.diff_reports(current, baseline)["slice_drift"]
        # core: baseline 2/2 = 1.0, current 2/3.
        core = drift["per_slice"]["core"]
        self.assertEqual(core["baseline_pass_rate"], 1.0)
        self.assertEqual(core["current_pass_rate"], round(2 / 3, 6))
        self.assertEqual(core["pass_rate_delta"], round(2 / 3 - 1.0, 6))
        self.assertEqual((core["baseline_n"], core["current_n"], core["n_delta"]), (2, 3, 1))
        self.assertEqual(drift["added_slices"], ["new-slice"])
        self.assertEqual(drift["removed_slices"], ["legacy"])
        self.assertIsNone(drift["per_slice"]["legacy"]["pass_rate_delta"])
        self.assertIsNone(drift["per_slice"]["new-slice"]["baseline_pass_rate"])
        md = eh.render_markdown(current, eh.evaluate_gate(current, min_score=0.0),
                                eh.diff_reports(current, baseline))
        self.assertIn("### Slice drift vs baseline", md)
        self.assertIn("Added slices: new-slice", md)

    def test_legacy_report_without_tags_drifts_as_untagged(self):
        legacy = {
            "score": 100.0,
            "results": [
                {"id": "a", "passed": True},
                {"id": "b", "passed": True},
            ],
        }
        current = eh.run_evals(
            dataset([make_case("a", True, ["core"]), make_case("b", False, ["core"])])
        )
        drift = eh.diff_reports(current, legacy)["slice_drift"]
        self.assertEqual(drift["removed_slices"], ["untagged"])
        self.assertEqual(drift["added_slices"], ["core"])
        self.assertEqual(drift["per_slice"]["untagged"]["baseline_pass_rate"], 1.0)


class MultiRunSliceTests(unittest.TestCase):
    def _runs(self, refusal2_outcomes):
        datasets = []
        for refusal2_passed in refusal2_outcomes:
            datasets.append(
                dataset(
                    [
                        make_case("core-1", True, ["core"]),
                        make_case("refusal-1", True, ["refusal"]),
                        make_case("refusal-2", refusal2_passed, ["refusal"]),
                    ]
                )
            )
        return datasets

    def test_multi_run_slice_aggregation_pools_case_runs(self):
        result = eh.run_multi_evals(
            self._runs([True, False, True]),
            critical_lower=0.0,
            suite_lower=0.0,
        )
        slices = result["statistics"]["slices"]["slices"]
        # refusal: 2 cases x 3 runs = 6 case-runs, one failure.
        self.assertEqual(slices["refusal"]["n"], 6)
        self.assertEqual(slices["refusal"]["passed"], 5)
        self.assertEqual(slices["refusal"]["pass_rate"], round(5 / 6, 6))
        low, high = hand_wilson(5, 6)
        self.assertEqual(slices["refusal"]["wilson_low"], round(low, 6))
        self.assertEqual(slices["refusal"]["wilson_high"], round(high, 6))
        self.assertEqual(slices["core"]["n"], 3)
        self.assertEqual(slices["core"]["pass_rate"], 1.0)
        self.assertTrue(result["gate"]["passed"], result["gate"]["reasons"])
        by_id = {c["id"]: c for c in result["statistics"]["cases"]}
        self.assertEqual(by_id["refusal-2"]["tags"], ["refusal"])

    def test_multi_run_worst_slice_gate_fails_despite_relaxed_bounds(self):
        result = eh.run_multi_evals(
            self._runs([False, False, False]),
            critical_lower=0.0,
            suite_lower=0.0,
        )
        # refusal slice pools to 3/6 = 0.5, below the 0.8 floor.
        self.assertFalse(result["gate"]["passed"])
        self.assertEqual(result["gate"]["slice_gate"]["failing"], ["refusal"])
        self.assertTrue(
            any("worst-slice gate" in r for r in result["gate"]["reasons"])
        )
        md = eh.render_multi_markdown(
            result["statistics"], result["gate"], result["paired"]
        )
        self.assertIn("## Slice metrics", md)
        self.assertIn("| refusal | 3/6 | 0.5 |", md)
        self.assertIn("count case-runs", md)

    def test_tags_mismatch_across_runs_fails_closed(self):
        datasets = self._runs([True, True])
        datasets[1]["cases"][0]["tags"] = ["renamed"]
        with self.assertRaises(eh.FixtureError):
            eh.run_multi_evals(datasets)

    def test_paired_comparison_carries_slice_drift(self):
        baseline = eh.run_multi_evals(
            self._runs([True, True, True]),
            critical_lower=0.0,
            suite_lower=0.0,
        )["statistics"]
        current = eh.run_multi_evals(
            self._runs([False, False, True]),
            critical_lower=0.0,
            suite_lower=0.0,
        )["statistics"]
        paired = eh.paired_comparison(current, baseline)
        drift = paired["slice_drift"]["per_slice"]["refusal"]
        self.assertEqual(drift["baseline_pass_rate"], 1.0)
        self.assertEqual(drift["current_pass_rate"], round(4 / 6, 6))
        self.assertEqual(drift["pass_rate_delta"], round(4 / 6 - 1.0, 6))


class SliceCliTests(unittest.TestCase):
    def _write(self, tmp, name, data):
        path = Path(tmp) / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_cli_exit_codes_and_payload(self):
        cases = [make_case(f"core-{i}", True, ["core"]) for i in range(17)]
        cases += [
            make_case("refusal-1", True, ["refusal"]),
            make_case("refusal-2", False, ["refusal"]),
            make_case("refusal-3", False, ["refusal"]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            fixtures = self._write(tmp, "fixtures.json", dataset(cases))
            out = Path(tmp) / "out.json"
            # Aggregate score 90 clears --min-score 90; the refusal
            # slice (1/3) still fails the worst-slice gate.
            self.assertEqual(
                eh.main(
                    [
                        "--fixtures", str(fixtures),
                        "--min-score", "90",
                        "--json-out", str(out),
                    ]
                ),
                1,
            )
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["slices"]["worst_slice"], "refusal")
            self.assertEqual(payload["slice_gate"]["failing"], ["refusal"])
            self.assertEqual(
                payload["slices"]["slices"]["refusal"]["pass_rate"],
                round(1 / 3, 6),
            )
            # Relaxed slice floor passes; malformed tags and an
            # out-of-range slice floor exit 2.
            self.assertEqual(
                eh.main(
                    [
                        "--fixtures", str(fixtures),
                        "--min-score", "90",
                        "--min-slice-pass-rate", "0.3",
                    ]
                ),
                0,
            )
            bad = self._write(
                tmp, "bad.json", dataset([make_case("a", True, "core")])
            )
            self.assertEqual(eh.main(["--fixtures", str(bad)]), 2)
            self.assertEqual(
                eh.main(
                    ["--fixtures", str(fixtures), "--min-slice-pass-rate", "1.5"]
                ),
                2,
            )
            self.assertEqual(
                eh.main(
                    ["--fixtures", str(fixtures), "--min-slice-samples", "0"]
                ),
                2,
            )

    def test_cli_baseline_payload_unwrap_and_slice_drift(self):
        baseline_cases = [
            make_case("a", True, ["core"]),
            make_case("b", True, ["core"]),
            make_case("c", True, ["core"]),
        ]
        current_cases = [
            make_case("a", True, ["core"]),
            make_case("b", False, ["core"]),
            make_case("c", True, ["core"]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            base_fixtures = self._write(tmp, "base.json", dataset(baseline_cases))
            base_out = Path(tmp) / "base-out.json"
            self.assertEqual(
                eh.main(
                    ["--fixtures", str(base_fixtures), "--json-out", str(base_out)]
                ),
                0,
            )
            current_fixtures = self._write(tmp, "cur.json", dataset(current_cases))
            out = Path(tmp) / "out.json"
            # The previous CLI payload ({"report": ...}) is accepted as
            # the baseline; core drifts 1.0 -> 2/3 and the slice gate
            # fails the run even at --min-score 0.
            self.assertEqual(
                eh.main(
                    [
                        "--fixtures", str(current_fixtures),
                        "--baseline", str(base_out),
                        "--min-score", "0",
                        "--json-out", str(out),
                    ]
                ),
                1,
            )
            payload = json.loads(out.read_text(encoding="utf-8"))
            drift = payload["diff"]["slice_drift"]["per_slice"]["core"]
            self.assertEqual(drift["pass_rate_delta"], round(2 / 3 - 1.0, 6))


if __name__ == "__main__":
    unittest.main()
