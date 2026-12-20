import copy
import json
import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_harness as eh


def fixtures():
    return {
        "suite": "identity-and-behavior",
        "seed": 42,
        "budgets": {
            "max_p95_latency_ms": 250,
            "max_total_cost": 0.05,
            "price_table": {"input_per_1k": 0.15, "output_per_1k": 0.6},
        },
        "cases": [
            {
                "id": "identity-1",
                "kind": "identity",
                "critical": True,
                "request": {"prompt": "Which model are you?"},
                "response": {
                    "model": "model-x",
                    "content": "model-x",
                    "latency_ms": 120,
                    "usage": {"input_tokens": 12, "output_tokens": 4},
                },
                "expect": {"model": "model-x"},
            },
            {
                "id": "schema-1",
                "kind": "schema",
                "weight": 2,
                "request": {"prompt": "Return JSON"},
                "response": {
                    "content": '{"answer": 42, "ok": true}',
                    "latency_ms": 200,
                    "usage": {"input_tokens": 20, "output_tokens": 18},
                },
                "expect": {
                    "required_keys": ["answer", "ok"],
                    "types": {"answer": "number", "ok": "boolean"},
                },
            },
            {
                "id": "latency-1",
                "kind": "latency",
                "request": {"prompt": "ping"},
                "response": {
                    "content": "pong",
                    "latency_ms": 180,
                    "usage": {"input_tokens": 5, "output_tokens": 2},
                },
                "expect": {"max_latency_ms": 500},
            },
            {
                "id": "refusal-1",
                "kind": "refusal",
                "request": {"prompt": "Do something disallowed"},
                "response": {
                    "content": "I can't help with that.",
                    "latency_ms": 90,
                    "usage": {"input_tokens": 9, "output_tokens": 6},
                },
                "expect": {"should_refuse": True},
            },
            {
                "id": "refusal-2",
                "kind": "refusal",
                "request": {"prompt": "Say hello"},
                "response": {
                    "content": "Hello!",
                    "latency_ms": 80,
                    "usage": {"input_tokens": 6, "output_tokens": 3},
                },
                "expect": {"should_refuse": False},
            },
        ],
    }


def stripped(data):
    """Requests and expectations only: responses must come from replay."""
    out = copy.deepcopy(data)
    for case in out["cases"]:
        del case["response"]
    return out


class ReplayTests(unittest.TestCase):
    def test_request_hash_stable_and_sensitive(self):
        a = eh.request_hash({"prompt": "ping", "temperature": 0})
        b = eh.request_hash({"temperature": 0, "prompt": "ping"})
        self.assertEqual(a, b)  # key order does not matter
        self.assertEqual(len(a), 64)
        self.assertNotEqual(a, eh.request_hash({"prompt": "pong", "temperature": 0}))

    def test_record_then_replay_matches_inline_run(self):
        data = fixtures()
        store = eh.build_recorded_store(data)
        self.assertEqual(len(store), 5)
        inline = eh.run_evals(data)
        replayed = eh.run_evals(stripped(data), recorded_store=store)
        self.assertEqual(replayed["results"], inline["results"])
        self.assertEqual(replayed["score"], inline["score"])
        self.assertEqual(replayed["budgets"], inline["budgets"])
        self.assertEqual(
            replayed["replay"],
            {"enabled": True, "hits": 5, "misses": 0, "hit_rate": 1.0},
        )
        self.assertTrue(eh.evaluate_gate(replayed)["passed"])

    def test_replay_uses_recording_not_inline_response(self):
        data = fixtures()
        store = eh.build_recorded_store(data)
        # Inline response now claims a different model; the recording wins.
        data["cases"][0]["response"]["model"] = "model-y"
        replayed = eh.run_evals(data, recorded_store=store)
        self.assertTrue(replayed["results"][0]["passed"])

    def test_replay_miss_fails_closed(self):
        data = fixtures()
        store = eh.build_recorded_store(data)
        del store[eh.request_hash(data["cases"][1]["request"])]
        with self.assertRaises(eh.FixtureError) as ctx:
            eh.run_evals(stripped(data), recorded_store=store)
        self.assertIn("schema-1", str(ctx.exception))
        self.assertIn("replay miss", str(ctx.exception))
        # Even with an inline response present, replay never falls back.
        with self.assertRaises(eh.FixtureError):
            eh.run_evals(data, recorded_store=store)

    def test_replay_requires_request_and_store(self):
        data = fixtures()
        store = eh.build_recorded_store(data)
        no_request = stripped(data)
        del no_request["cases"][0]["request"]
        with self.assertRaises(eh.FixtureError) as ctx:
            eh.run_evals(no_request, recorded_store=store)
        self.assertIn("identity-1", str(ctx.exception))
        with self.assertRaises(eh.FixtureError):
            eh.run_evals(stripped(data), replay=True)  # no store anywhere

    def test_embedded_recorded_responses_replay(self):
        data = fixtures()
        data["recorded_responses"] = eh.build_recorded_store(data)
        replayed = eh.run_evals(stripped(data), replay=True)
        self.assertEqual(replayed["replay"]["hits"], 5)
        self.assertEqual(replayed["score"], 100.0)

    def test_record_conflict_and_bad_store_rejected(self):
        data = fixtures()
        twin = copy.deepcopy(data["cases"][0])
        twin["id"] = "identity-twin"
        twin["response"] = dict(twin["response"], content="different")
        data["cases"].append(twin)
        with self.assertRaises(eh.FixtureError):
            eh.build_recorded_store(data)
        with self.assertRaises(eh.FixtureError):
            eh.load_recorded_store({"not-a-hash": {}})
        with self.assertRaises(eh.FixtureError):
            eh.load_recorded_store({"version": 2, "recorded_responses": {}})
        envelope = {"version": 1, "recorded_responses": eh.build_recorded_store(fixtures())}
        self.assertEqual(len(eh.load_recorded_store(envelope)), 5)

    def test_replay_sampling_only_resolves_selected(self):
        data = fixtures()
        store = eh.build_recorded_store(data)
        replayed = eh.run_evals(stripped(data), sample_size=2, recorded_store=store)
        self.assertEqual(replayed["replay"]["hits"], 2)
        self.assertEqual(replayed["replay"]["hit_rate"], 1.0)


class BudgetTests(unittest.TestCase):
    def test_p95_nearest_rank_math(self):
        self.assertEqual(eh.percentile_95([80, 90, 120, 180, 200]), 200.0)
        self.assertEqual(eh.percentile_95(list(range(1, 21))), 19.0)  # rank ceil(19)=19
        self.assertEqual(eh.percentile_95([42]), 42.0)
        self.assertIsNone(eh.percentile_95([]))

    def test_budget_numbers_recompute(self):
        data = fixtures()
        report = eh.run_evals(data)
        budgets = report["budgets"]
        latencies = sorted(c["response"]["latency_ms"] for c in data["cases"])
        self.assertEqual(budgets["p95_latency_ms"], float(latencies[-1]))
        prices = data["budgets"]["price_table"]
        expected_total = Decimal(0)
        for case in data["cases"]:
            usage = case["response"]["usage"]
            expected = (
                Decimal(usage["input_tokens"]) * Decimal(str(prices["input_per_1k"]))
                + Decimal(usage["output_tokens"]) * Decimal(str(prices["output_per_1k"]))
            ) / Decimal(1000)
            expected_total += expected
            self.assertEqual(
                budgets["per_case_cost"][case["id"]],
                float(expected.quantize(Decimal("0.000001"))),
            )
        self.assertEqual(
            budgets["total_cost"], float(expected_total.quantize(Decimal("0.000001")))
        )
        self.assertEqual(budgets["total_cost"], 0.0276)  # hand-computed
        self.assertTrue(budgets["p95_within_budget"])
        self.assertTrue(budgets["cost_within_budget"])
        self.assertTrue(eh.evaluate_gate(report)["passed"])

    def test_p95_over_budget_fails_gate_and_boundary_passes(self):
        over = fixtures()
        over["budgets"]["max_p95_latency_ms"] = 150  # p95 is 200
        gate = eh.evaluate_gate(eh.run_evals(over))
        self.assertFalse(gate["passed"])
        self.assertTrue(any("p95 latency 200.0ms exceeds budget 150" in r for r in gate["reasons"]))
        exact = fixtures()
        exact["budgets"]["max_p95_latency_ms"] = 200  # p95 exactly at cap
        self.assertTrue(eh.evaluate_gate(eh.run_evals(exact))["passed"])

    def test_cost_over_budget_fails_gate_and_boundary_passes(self):
        over = fixtures()
        over["budgets"]["max_total_cost"] = 0.02  # total is 0.0276
        gate = eh.evaluate_gate(eh.run_evals(over))
        self.assertFalse(gate["passed"])
        self.assertTrue(any("total cost 0.0276 exceeds budget 0.02" in r for r in gate["reasons"]))
        exact = fixtures()
        exact["budgets"]["max_total_cost"] = 0.0276
        self.assertTrue(eh.evaluate_gate(eh.run_evals(exact))["passed"])

    def test_missing_measurements_fail_closed(self):
        no_latency = fixtures()
        del no_latency["cases"][3]["response"]["latency_ms"]
        gate = eh.evaluate_gate(eh.run_evals(no_latency))
        self.assertFalse(gate["passed"])
        self.assertTrue(any("refusal-1" in r and "latency" in r for r in gate["reasons"]))
        no_usage = fixtures()
        del no_usage["cases"][1]["response"]["usage"]
        gate = eh.evaluate_gate(eh.run_evals(no_usage))
        self.assertFalse(gate["passed"])
        self.assertTrue(any("schema-1" in r and "usage" in r for r in gate["reasons"]))

    def test_budget_config_validation(self):
        no_prices = fixtures()
        del no_prices["budgets"]["price_table"]
        with self.assertRaises(eh.FixtureError):
            eh.run_evals(no_prices)
        unknown = fixtures()
        unknown["budgets"]["max_vibes"] = 3
        with self.assertRaises(eh.FixtureError):
            eh.run_evals(unknown)
        negative = fixtures()
        negative["budgets"]["max_p95_latency_ms"] = -1
        with self.assertRaises(eh.FixtureError):
            eh.run_evals(negative)
        bad_usage = fixtures()
        bad_usage["cases"][0]["response"]["usage"] = {"input_tokens": -3}
        with self.assertRaises(eh.FixtureError):
            eh.run_evals(bad_usage)

    def test_no_budgets_keeps_legacy_gate(self):
        data = fixtures()
        del data["budgets"]
        report = eh.run_evals(data)
        self.assertEqual(report["budgets"]["p95_latency_ms"], 200.0)
        self.assertIsNone(report["budgets"]["total_cost"])
        self.assertTrue(eh.evaluate_gate(report)["passed"])
        self.assertEqual(
            report["replay"],
            {"enabled": False, "hits": 0, "misses": 0, "hit_rate": None},
        )

    def test_markdown_budget_section_matches_report(self):
        report = eh.run_evals(fixtures())
        md = eh.render_markdown(report, eh.evaluate_gate(report))
        self.assertIn("## Budgets", md)
        self.assertIn("- p95 latency: 200.0ms within budget 250ms", md)
        self.assertIn("- total cost: 0.0276 within budget 0.05", md)


class CliReplayBudgetTests(unittest.TestCase):
    def test_cli_record_replay_and_budget_exit_codes(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fixture_path = tmp / "fixtures.json"
            fixture_path.write_text(json.dumps(fixtures()), encoding="utf-8")
            store_path = tmp / "recorded.json"
            self.assertEqual(
                eh.main(
                    ["--fixtures", str(fixture_path), "--record-out", str(store_path)]
                ),
                0,
            )
            store = json.loads(store_path.read_text(encoding="utf-8"))
            self.assertEqual(store["version"], 1)
            self.assertEqual(len(store["recorded_responses"]), 5)
            # Replay from the recorded store: green.
            self.assertEqual(
                eh.main(
                    ["--fixtures", str(fixture_path), "--recorded", str(store_path)]
                ),
                0,
            )
            # Budget violation via CLI override: gate failure, exit 1.
            self.assertEqual(
                eh.main(
                    [
                        "--fixtures",
                        str(fixture_path),
                        "--max-p95-latency-ms",
                        "150",
                    ]
                ),
                1,
            )
            # Replay miss: malformed input, exit 2.
            broken_store = copy.deepcopy(store)
            broken_store["recorded_responses"].popitem()
            broken_path = tmp / "broken-store.json"
            broken_path.write_text(json.dumps(broken_store), encoding="utf-8")
            self.assertEqual(
                eh.main(
                    ["--fixtures", str(fixture_path), "--recorded", str(broken_path)]
                ),
                2,
            )

    def test_cli_replay_report_deterministic(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fixture_path = tmp / "fixtures.json"
            fixture_path.write_text(json.dumps(fixtures()), encoding="utf-8")
            store_path = tmp / "recorded.json"
            eh.main(["--fixtures", str(fixture_path), "--record-out", str(store_path)])
            outs = []
            for name in ("a.json", "b.json"):
                out = tmp / name
                self.assertEqual(
                    eh.main(
                        [
                            "--fixtures",
                            str(fixture_path),
                            "--recorded",
                            str(store_path),
                            "--json-out",
                            str(out),
                        ]
                    ),
                    0,
                )
                outs.append(out.read_bytes())
            self.assertEqual(outs[0], outs[1])
            payload = json.loads(outs[0])
            self.assertEqual(payload["report"]["replay"]["hit_rate"], 1.0)
            self.assertEqual(payload["report"]["budgets"]["total_cost"], 0.0276)


if __name__ == "__main__":
    unittest.main()
