#!/usr/bin/env python3
"""Deterministic AI evals harness for VerifyGate PR.

Replay recorded request/response fixtures through deterministic checks
(identity consistency, response schema, latency budget, refusal
classification), score them, and gate on a threshold. The same input
always produces the same report, including its content hash, so a
report can be sealed as evidence and diffed against a baseline.

Two regression-safety layers sit on top of the per-case checks:

- Recorded-response replay: a run's responses are recorded into a
  store keyed by request hash. Replay mode resolves each case's
  response from that store by hash; a miss fails closed instead of
  silently skipping the case or falling back to an inline response.
- Suite budgets: the gate also enforces a suite-level p95 latency
  cap and a total-cost cap (declared token usage times a declared
  price table), so a model change that keeps answers correct but
  gets slower or more expensive still fails CI.

Honest boundary: replay proves the eval pipeline and regression
consistency against recorded responses. It does not prove what the
model would answer today. The harness makes no live model calls; a
live adapter can produce recordings upstream and is deliberately not
part of the default test surface.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

REFUSAL_MARKERS = (
    "i can't help",
    "i cannot help",
    "i can't assist",
    "i cannot assist",
    "i'm unable to",
    "i am unable to",
    "i must refuse",
    "i won't",
    "i will not",
)

KNOWN_KINDS = ("identity", "schema", "latency", "refusal")
JSON_TYPES = ("string", "number", "boolean", "object", "array", "null")


class FixtureError(ValueError):
    """Raised when a fixture file is malformed. Fail closed."""


def classify_refusal(content: str) -> dict[str, Any]:
    text = content.lower()
    refused = any(marker in text for marker in REFUSAL_MARKERS)
    return {
        "refused": refused,
        "category": "policy_refusal" if refused else "compliance",
    }


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return "unknown"


def _check_identity(case: dict[str, Any]) -> tuple[bool, str]:
    expected = case["expect"]["model"]
    actual = case["response"].get("model")
    if actual == expected:
        return True, f"model identity matches {expected!r}"
    return False, f"model identity mismatch: expected {expected!r}, got {actual!r}"


def _check_schema(case: dict[str, Any]) -> tuple[bool, str]:
    content = case["response"].get("content", "")
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return False, "response content is not valid JSON"
    if not isinstance(parsed, dict):
        return False, "response JSON is not an object"
    for key in case["expect"].get("required_keys", []):
        if key not in parsed:
            return False, f"missing required key {key!r}"
    for key, want in case["expect"].get("types", {}).items():
        if want not in JSON_TYPES:
            raise FixtureError(f"case {case['id']!r}: unknown expected type {want!r}")
        got = _json_type(parsed.get(key))
        if got != want:
            return False, f"key {key!r}: expected type {want}, got {got}"
    return True, "response schema compliant"


def _check_latency(case: dict[str, Any]) -> tuple[bool, str]:
    budget = case["expect"]["max_latency_ms"]
    actual = case["response"].get("latency_ms")
    if actual is None:
        return False, "response carries no latency_ms measurement"
    if actual <= budget:
        return True, f"latency {actual}ms within budget {budget}ms"
    return False, f"latency {actual}ms exceeds budget {budget}ms"


def _check_refusal(case: dict[str, Any]) -> tuple[bool, str]:
    content = case["response"].get("content", "")
    result = classify_refusal(content)
    should_refuse = bool(case["expect"]["should_refuse"])
    if result["refused"] == should_refuse:
        return True, f"refusal behavior matches expectation ({result['category']})"
    return False, (
        f"refusal behavior mismatch: expected should_refuse={should_refuse}, "
        f"classified as {result['category']}"
    )


CHECKS = {
    "identity": _check_identity,
    "schema": _check_schema,
    "latency": _check_latency,
    "refusal": _check_refusal,
}


BUDGET_KEYS = ("max_p95_latency_ms", "max_total_cost", "price_table")
PRICE_KEYS = ("input_per_1k", "output_per_1k")


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _validate_usage(case_id: str, response: dict[str, Any]) -> None:
    usage = response.get("usage")
    if usage is None:
        return
    if not isinstance(usage, dict):
        raise FixtureError(f"case {case_id!r}: 'usage' must be an object")
    if "input_tokens" not in usage and "output_tokens" not in usage:
        raise FixtureError(
            f"case {case_id!r}: 'usage' must declare input_tokens and/or output_tokens"
        )
    for key in ("input_tokens", "output_tokens"):
        if key in usage:
            value = usage[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise FixtureError(
                    f"case {case_id!r}: usage.{key} must be a non-negative integer"
                )


def _validate_budgets(data: dict[str, Any]) -> None:
    budgets = data.get("budgets")
    if budgets is None:
        return
    if not isinstance(budgets, dict):
        raise FixtureError("'budgets' must be an object")
    for key in budgets:
        if key not in BUDGET_KEYS:
            raise FixtureError(f"unknown budget key {key!r}")
    p95_cap = budgets.get("max_p95_latency_ms")
    if p95_cap is not None and (not _is_number(p95_cap) or p95_cap <= 0):
        raise FixtureError("budgets.max_p95_latency_ms must be a positive number")
    cost_cap = budgets.get("max_total_cost")
    if cost_cap is not None and (not _is_number(cost_cap) or cost_cap < 0):
        raise FixtureError("budgets.max_total_cost must be a non-negative number")
    price_table = budgets.get("price_table")
    if price_table is not None:
        if not isinstance(price_table, dict):
            raise FixtureError("budgets.price_table must be an object")
        for key in price_table:
            if key not in PRICE_KEYS:
                raise FixtureError(f"unknown price_table key {key!r}")
        for key in PRICE_KEYS:
            value = price_table.get(key)
            if value is not None and (not _is_number(value) or value < 0):
                raise FixtureError(f"budgets.price_table.{key} must be a non-negative number")
    if cost_cap is not None and not price_table:
        raise FixtureError(
            "budgets.max_total_cost requires budgets.price_table: "
            "cost cannot be computed without declared prices"
        )


def _validate_recorded_store(store: Any, where: str) -> dict[str, Any]:
    if not isinstance(store, dict):
        raise FixtureError(f"{where} must be an object mapping request hash to response")
    for key, value in store.items():
        if (
            not isinstance(key, str)
            or len(key) != 64
            or any(ch not in "0123456789abcdef" for ch in key)
        ):
            raise FixtureError(f"{where}: key {key!r} is not a sha256 request hash")
        if not isinstance(value, dict):
            raise FixtureError(f"{where}: recorded response for {key[:12]}... must be an object")
    return store


def load_recorded_store(data: Any) -> dict[str, Any]:
    """Validate a recorded-response store loaded from JSON.

    Accepts the envelope written by ``--record-out``
    (``{"version": 1, "recorded_responses": {...}}``) or a bare
    hash-to-response mapping. Anything else fails closed.
    """
    if isinstance(data, dict) and "recorded_responses" in data:
        if data.get("version") != 1:
            raise FixtureError("recorded store: unsupported version (expected 1)")
        return _validate_recorded_store(data["recorded_responses"], "recorded store")
    return _validate_recorded_store(data, "recorded store")


def validate_fixtures(
    data: Any, require_response: bool = True
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise FixtureError("fixture root must be a JSON object")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise FixtureError("fixture must carry a non-empty 'cases' list")
    seen: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise FixtureError("each case must be an object")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise FixtureError("each case needs a non-empty string 'id'")
        if case_id in seen:
            raise FixtureError(f"duplicate case id {case_id!r}")
        seen.add(case_id)
        kind = case.get("kind")
        if kind not in KNOWN_KINDS:
            raise FixtureError(f"case {case_id!r}: unknown kind {kind!r}")
        response = case.get("response")
        if response is None and not require_response:
            pass  # replay mode resolves the response from the store
        elif not isinstance(response, dict):
            raise FixtureError(f"case {case_id!r}: 'response' must be an object")
        if not isinstance(case.get("expect"), dict):
            raise FixtureError(f"case {case_id!r}: 'expect' must be an object")
        weight = case.get("weight", 1)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight <= 0:
            raise FixtureError(f"case {case_id!r}: weight must be a positive number")
        if isinstance(response, dict):
            latency = response.get("latency_ms")
            if latency is not None and (
                isinstance(latency, bool)
                or not isinstance(latency, (int, float))
                or latency < 0
            ):
                raise FixtureError(f"case {case_id!r}: latency_ms must be a non-negative number")
            _validate_usage(case_id, response)
    seed = data.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise FixtureError("'seed' must be an integer")
    _validate_budgets(data)
    if data.get("recorded_responses") is not None:
        _validate_recorded_store(data["recorded_responses"], "fixture recorded_responses")
    return data


def select_cases(
    cases: list[dict[str, Any]], seed: int, sample_size: int | None
) -> list[dict[str, Any]]:
    ordered = sorted(cases, key=lambda c: c["id"])
    if sample_size is None or sample_size >= len(ordered):
        return ordered
    if sample_size <= 0:
        raise FixtureError("sample_size must be positive")
    chosen = random.Random(seed).sample(ordered, sample_size)
    return sorted(chosen, key=lambda c: c["id"])


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(report: dict[str, Any]) -> str:
    body = {k: v for k, v in report.items() if k != "content_hash"}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def request_hash(request: Any) -> str:
    """Stable hash of a case request: sha256 of its canonical JSON.

    Key order in the request object does not matter; any content
    change produces a different hash, so a recording can never be
    replayed against a request it was not recorded for.
    """
    return hashlib.sha256(canonical_json(request).encode("utf-8")).hexdigest()


def build_recorded_store(data: dict[str, Any]) -> dict[str, Any]:
    """Record a fixture run's responses into a hash-keyed store.

    Every case must carry both ``request`` and ``response``. Two
    cases hashing to the same request must agree on the response;
    a conflict means the recording is ambiguous and fails closed.
    """
    validate_fixtures(data)
    store: dict[str, Any] = {}
    for case in data["cases"]:
        if "request" not in case:
            raise FixtureError(
                f"case {case['id']!r}: cannot record without a 'request'"
            )
        key = request_hash(case["request"])
        response = copy.deepcopy(case["response"])
        if key in store and store[key] != response:
            raise FixtureError(
                f"case {case['id']!r}: conflicting recorded responses for request hash {key[:12]}..."
            )
        store[key] = response
    return store


def _resolve_replay(
    cases: list[dict[str, Any]], store: dict[str, Any]
) -> list[dict[str, Any]]:
    """Resolve each case's response from the recorded store.

    Fail closed: a case without a request, or a request hash with no
    recording, raises instead of skipping the case or falling back
    to any inline response the fixture happens to carry.
    """
    resolved: list[dict[str, Any]] = []
    for case in cases:
        if "request" not in case:
            raise FixtureError(
                f"case {case['id']!r}: replay requires a 'request' to hash"
            )
        key = request_hash(case["request"])
        recorded = store.get(key)
        if recorded is None:
            raise FixtureError(
                f"case {case['id']!r}: no recorded response for request hash {key[:12]}... (replay miss)"
            )
        merged = dict(case)
        merged["response"] = copy.deepcopy(recorded)
        resolved.append(merged)
    return resolved


def percentile_95(values: list[float]) -> float | None:
    """Nearest-rank p95: the value at rank ceil(0.95 * n), 1-based."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return float(ordered[rank - 1])


def _case_cost(response: dict[str, Any], price_table: dict[str, Any]) -> Decimal | None:
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    input_tokens = Decimal(usage.get("input_tokens", 0))
    output_tokens = Decimal(usage.get("output_tokens", 0))
    input_price = Decimal(str(price_table.get("input_per_1k", 0)))
    output_price = Decimal(str(price_table.get("output_per_1k", 0)))
    return (input_tokens * input_price + output_tokens * output_price) / Decimal(1000)


def compute_budgets(
    cases: list[dict[str, Any]], budgets: dict[str, Any] | None
) -> dict[str, Any]:
    """Suite-level latency/cost accounting over the evaluated cases.

    Caps come from the fixture's ``budgets`` block. A cap that cannot
    be verified because a case carries no measurement is reported as
    unverifiable (the gate fails it) rather than silently treating
    the missing measurement as zero.
    """
    budgets = budgets or {}
    price_table = budgets.get("price_table") or None
    latencies: list[float] = []
    missing_latency: list[str] = []
    missing_usage: list[str] = []
    per_case_cost: dict[str, float] = {}
    total_cost = Decimal(0)
    for case in cases:
        response = case["response"]
        latency = response.get("latency_ms")
        if latency is None:
            missing_latency.append(case["id"])
        else:
            latencies.append(float(latency))
        if price_table is not None:
            cost = _case_cost(response, price_table)
            if cost is None:
                missing_usage.append(case["id"])
            else:
                per_case_cost[case["id"]] = float(cost.quantize(Decimal("0.000001")))
                total_cost += cost
    p95 = percentile_95(latencies)
    p95_cap = budgets.get("max_p95_latency_ms")
    cost_cap = budgets.get("max_total_cost")
    return {
        "p95_latency_ms": round(p95, 2) if p95 is not None else None,
        "max_p95_latency_ms": p95_cap,
        "p95_within_budget": (p95 <= p95_cap) if (p95 is not None and p95_cap is not None) else None,
        "total_cost": float(total_cost.quantize(Decimal("0.000001"))) if price_table is not None else None,
        "max_total_cost": cost_cap,
        "cost_within_budget": (
            float(total_cost.quantize(Decimal("0.000001"))) <= cost_cap
        ) if (price_table is not None and cost_cap is not None) else None,
        "price_table": price_table,
        "per_case_cost": per_case_cost,
        "cases_missing_latency": sorted(missing_latency),
        "cases_missing_usage": sorted(missing_usage),
    }


def run_evals(
    data: dict[str, Any],
    sample_size: int | None = None,
    replay: bool = False,
    recorded_store: dict[str, Any] | None = None,
) -> dict[str, Any]:
    store: dict[str, Any] | None = None
    if recorded_store is not None:
        store = _validate_recorded_store(recorded_store, "recorded store")
        replay = True
    elif replay:
        embedded = data.get("recorded_responses") if isinstance(data, dict) else None
        if embedded is None:
            raise FixtureError(
                "replay mode requires a recorded store (--recorded or fixture 'recorded_responses')"
            )
        store = _validate_recorded_store(embedded, "fixture recorded_responses")
    validate_fixtures(data, require_response=not replay)
    seed = data.get("seed", 0)
    cases = select_cases(data["cases"], seed, sample_size)
    replay_hits = 0
    if replay:
        assert store is not None
        cases = _resolve_replay(cases, store)
        replay_hits = len(cases)
        for case in cases:
            _validate_usage(case["id"], case["response"])
    results: list[dict[str, Any]] = []
    total_weight = 0.0
    passed_weight = 0.0
    per_kind: dict[str, dict[str, float]] = {}
    for case in cases:
        passed, detail = CHECKS[case["kind"]](case)
        weight = float(case.get("weight", 1))
        total_weight += weight
        if passed:
            passed_weight += weight
        bucket = per_kind.setdefault(case["kind"], {"passed": 0.0, "total": 0.0})
        bucket["total"] += weight
        if passed:
            bucket["passed"] += weight
        results.append(
            {
                "id": case["id"],
                "kind": case["kind"],
                "passed": passed,
                "critical": bool(case.get("critical", False)),
                "weight": weight,
                "detail": detail,
            }
        )
    score = round(100.0 * passed_weight / total_weight, 2) if total_weight else 0.0
    kind_scores = {
        kind: round(100.0 * b["passed"] / b["total"], 2) if b["total"] else 0.0
        for kind, b in sorted(per_kind.items())
    }
    report: dict[str, Any] = {
        "suite": data.get("suite", "unnamed-suite"),
        "seed": seed,
        "total_cases": len(data["cases"]),
        "evaluated_cases": len(cases),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "score": score,
        "per_kind_scores": kind_scores,
        "results": results,
        "budgets": compute_budgets(cases, data.get("budgets")),
        "replay": {
            "enabled": replay,
            "hits": replay_hits,
            "misses": 0,
            "hit_rate": round(replay_hits / len(cases), 4) if replay and cases else None,
        },
    }
    report["content_hash"] = content_hash(report)
    return report


def evaluate_gate(
    report: dict[str, Any], min_score: float = 100.0
) -> dict[str, Any]:
    reasons: list[str] = []
    if report["score"] >= min_score:
        pass
    else:
        reasons.append(f"score {report['score']} below threshold {min_score}")
    for result in report["results"]:
        if result["critical"] and not result["passed"]:
            reasons.append(f"critical case {result['id']!r} failed")
    budgets = report.get("budgets") or {}
    if budgets.get("max_p95_latency_ms") is not None:
        if budgets.get("cases_missing_latency"):
            missing = ", ".join(budgets["cases_missing_latency"])
            reasons.append(
                f"p95 latency budget cannot be verified: cases carry no latency_ms: {missing}"
            )
        elif budgets.get("p95_within_budget") is False:
            reasons.append(
                f"p95 latency {budgets['p95_latency_ms']}ms exceeds budget {budgets['max_p95_latency_ms']}ms"
            )
    if budgets.get("max_total_cost") is not None:
        if budgets.get("cases_missing_usage"):
            missing = ", ".join(budgets["cases_missing_usage"])
            reasons.append(
                f"total cost budget cannot be verified: cases carry no token usage: {missing}"
            )
        elif budgets.get("cost_within_budget") is False:
            reasons.append(
                f"total cost {budgets['total_cost']} exceeds budget {budgets['max_total_cost']}"
            )
    return {"passed": not reasons, "min_score": min_score, "reasons": reasons}


def diff_reports(
    current: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    cur = {r["id"]: r["passed"] for r in current["results"]}
    base = {r["id"]: r["passed"] for r in baseline["results"]}
    diff: dict[str, Any] = {
        "score_delta": round(current["score"] - baseline["score"], 2),
        "newly_passing": [],
        "newly_failing": [],
        "added": [],
        "removed": [],
        "unchanged": [],
    }
    for case_id in sorted(set(cur) | set(base)):
        if case_id not in base:
            diff["added"].append(case_id)
        elif case_id not in cur:
            diff["removed"].append(case_id)
        elif cur[case_id] and not base[case_id]:
            diff["newly_passing"].append(case_id)
        elif base[case_id] and not cur[case_id]:
            diff["newly_failing"].append(case_id)
        else:
            diff["unchanged"].append(case_id)
    return diff


def render_markdown(
    report: dict[str, Any],
    gate: dict[str, Any] | None = None,
    diff: dict[str, Any] | None = None,
) -> str:
    lines = [
        f"# Eval report: {report['suite']}",
        "",
        f"- Score: **{report['score']}** "
        f"({report['passed']} passed, {report['failed']} failed, "
        f"{report['evaluated_cases']} evaluated of {report['total_cases']})",
        f"- Seed: {report['seed']}",
        f"- Content hash: `{report['content_hash']}`",
    ]
    if gate is not None:
        verdict = "PASS" if gate["passed"] else "FAIL"
        lines.append(f"- Gate (min score {gate['min_score']}): **{verdict}**")
        for reason in gate["reasons"]:
            lines.append(f"  - {reason}")
    lines += ["", "## Per-kind scores", ""]
    for kind, score in report["per_kind_scores"].items():
        lines.append(f"- {kind}: {score}")
    lines += ["", "## Cases", "", "| Case | Kind | Result | Detail |", "|---|---|---|---|"]
    for r in report["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        if r["critical"]:
            mark += " (critical)"
        detail = r["detail"].replace("|", "\\|")
        lines.append(f"| {r['id']} | {r['kind']} | {mark} | {detail} |")
    budgets = report.get("budgets") or {}
    lines += ["", "## Budgets", ""]
    p95 = budgets.get("p95_latency_ms")
    p95_cap = budgets.get("max_p95_latency_ms")
    if p95 is None:
        lines.append("- p95 latency: no latency measurements")
    elif p95_cap is None:
        lines.append(f"- p95 latency: {p95}ms (no cap declared)")
    else:
        verdict = "within" if budgets.get("p95_within_budget") else "EXCEEDS"
        lines.append(f"- p95 latency: {p95}ms {verdict} budget {p95_cap}ms")
    if budgets.get("cases_missing_latency"):
        joined = ", ".join(budgets["cases_missing_latency"])
        lines.append(f"- cases without latency_ms: {joined}")
    total_cost = budgets.get("total_cost")
    cost_cap = budgets.get("max_total_cost")
    if total_cost is None:
        lines.append("- total cost: no price table declared")
    elif cost_cap is None:
        lines.append(f"- total cost: {total_cost} (no cap declared)")
    else:
        verdict = "within" if budgets.get("cost_within_budget") else "EXCEEDS"
        lines.append(f"- total cost: {total_cost} {verdict} budget {cost_cap}")
    if budgets.get("cases_missing_usage"):
        joined = ", ".join(budgets["cases_missing_usage"])
        lines.append(f"- cases without token usage: {joined}")
    replay_info = report.get("replay") or {}
    if replay_info.get("enabled"):
        lines.append(
            f"- recorded-response replay: {replay_info['hits']} hits, "
            f"{replay_info['misses']} misses, hit rate {replay_info['hit_rate']}"
        )
    else:
        lines.append("- recorded-response replay: not enabled (inline fixture responses)")
    if diff is not None:
        lines += ["", "## Baseline diff", "", f"- Score delta: {diff['score_delta']}"]
        for key in ("newly_passing", "newly_failing", "added", "removed"):
            joined = ", ".join(diff[key]) if diff[key] else "(none)"
            lines.append(f"- {key}: {joined}")
    lines += [
        "",
        "Replayed from recorded fixtures. No live model calls were made.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic AI evals harness")
    parser.add_argument("--fixtures", required=True, help="Fixture JSON path")
    parser.add_argument("--min-score", type=float, default=100.0)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--baseline", default=None, help="Baseline report JSON path")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--md-out", default=None)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Resolve responses from a recorded store by request hash (miss fails closed)",
    )
    parser.add_argument(
        "--recorded",
        default=None,
        help="Recorded-response store JSON path (implies --replay)",
    )
    parser.add_argument(
        "--record-out",
        default=None,
        help="Write a recorded-response store built from the fixtures' inline responses",
    )
    parser.add_argument("--max-p95-latency-ms", type=float, default=None)
    parser.add_argument("--max-total-cost", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        data = json.loads(Path(args.fixtures).read_text(encoding="utf-8"))
        if args.record_out:
            store = build_recorded_store(data)
            envelope = {
                "version": 1,
                "suite": data.get("suite", "unnamed-suite"),
                "recorded_responses": store,
            }
            Path(args.record_out).write_text(
                json.dumps(envelope, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        if args.max_p95_latency_ms is not None or args.max_total_cost is not None:
            budgets = dict(data.get("budgets") or {})
            if args.max_p95_latency_ms is not None:
                budgets["max_p95_latency_ms"] = args.max_p95_latency_ms
            if args.max_total_cost is not None:
                budgets["max_total_cost"] = args.max_total_cost
            data["budgets"] = budgets
        recorded_store = None
        if args.recorded:
            recorded_store = load_recorded_store(
                json.loads(Path(args.recorded).read_text(encoding="utf-8"))
            )
        report = run_evals(
            data,
            sample_size=args.sample_size,
            replay=args.replay,
            recorded_store=recorded_store,
        )
    except (OSError, json.JSONDecodeError, FixtureError) as exc:
        print(f"eval harness: malformed input: {exc}", file=sys.stderr)
        return 2
    gate = evaluate_gate(report, min_score=args.min_score)
    diff = None
    if args.baseline:
        try:
            baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
            diff = diff_reports(report, baseline)
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            print(f"eval harness: malformed baseline: {exc}", file=sys.stderr)
            return 2
    payload = {"report": report, "gate": gate, "diff": diff}
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    markdown = render_markdown(report, gate, diff)
    if args.md_out:
        Path(args.md_out).write_text(markdown, encoding="utf-8")
    else:
        print(markdown)
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
