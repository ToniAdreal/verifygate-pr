#!/usr/bin/env python3
"""Deterministic AI evals harness for VerifyGate PR.

Replay recorded request/response fixtures through deterministic checks
(identity consistency, response schema, latency budget, refusal
classification), score them, and gate on a threshold. The same input
always produces the same report, including its content hash, so a
report can be sealed as evidence and diffed against a baseline.

Three regression-safety layers sit on top of the per-case checks:

- Recorded-response replay: a run's responses are recorded into a
  store keyed by request hash. Replay mode resolves each case's
  response from that store by hash; a miss fails closed instead of
  silently skipping the case or falling back to an inline response.
- Suite budgets: the gate also enforces a suite-level p95 latency
  cap and a total-cost cap (declared token usage times a declared
  price table), so a model change that keeps answers correct but
  gets slower or more expensive still fails CI.
- Multi-run statistics: the same suite run N times yields a per-case
  pass rate with a Wilson confidence interval. Critical cases must
  clear a lower-bound threshold and non-critical cases a weighted
  suite lower bound, so a flaky case cannot pass on one lucky run;
  a paired comparison against a baseline names cases whose interval
  moved entirely below the baseline interval. A single run (N=1)
  degenerates to the legacy score gate and says so in the report.
- LLM-as-judge calibration: recorded judge verdicts are scored
  against human labels (agreement rate, Cohen's kappa, per-label
  confusion / precision / recall) and gated on kappa, agreement,
  and sample-size floors before judge scores are trusted. Only
  recorded verdicts are read; no judge model is called.
- Known-failure baseline: an expected-fail registry (case id, reason,
  owner, expiry date) keeps pre-existing failures visible without
  blocking CI, while any newly failing case, and any registered
  failure past its expiry, blocks again. Registered cases that now
  pass are named for registry cleanup. The raw score still counts
  every failure; only the gate adjudicates the adjusted view.
- Slice-based metrics: cases carry author-labelled ``tags``; each
  tag is a capability slice with its own pass rate and Wilson
  interval, and a worst-slice gate fails the run when an
  adequately sampled slice drops below its pass-rate floor, so an
  aggregate score cannot hide a broken capability segment. Slices
  below the minimum sample size are reported by name but not
  adjudicated; untagged cases form their own ``untagged`` slice.
  Slices are author-labelled, never auto-clustered.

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
from datetime import date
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

UNTAGGED_SLICE = "untagged"
DEFAULT_MIN_SLICE_PASS_RATE = 0.8
DEFAULT_MIN_SLICE_SAMPLES = 3


class FixtureError(ValueError):
    """Raised when a fixture file is malformed. Fail closed."""


def normalize_tags(case_id: str, tags: Any) -> list[str]:
    """Validate and normalize a case's author-labelled slice tags.

    Tags must be a list of non-empty strings; surrounding whitespace
    is stripped, duplicates collapse, and the result is sorted so
    reports are deterministic regardless of authoring order. The
    name ``untagged`` is reserved for the bucket that collects
    cases with no tags, so an author tag cannot silently merge
    into it. Anything malformed fails closed.
    """
    if not isinstance(tags, list):
        raise FixtureError(f"case {case_id!r}: 'tags' must be a list of strings")
    normalized: set[str] = set()
    for tag in tags:
        if not isinstance(tag, str) or not tag.strip():
            raise FixtureError(
                f"case {case_id!r}: each tag must be a non-empty string"
            )
        cleaned = tag.strip()
        if cleaned == UNTAGGED_SLICE:
            raise FixtureError(
                f"case {case_id!r}: tag {UNTAGGED_SLICE!r} is reserved for "
                "cases without tags"
            )
        normalized.add(cleaned)
    return sorted(normalized)


def case_tags(case: dict[str, Any]) -> list[str]:
    """Normalized author tags for a case/result; ``[]`` when absent."""
    if "tags" not in case or case["tags"] is None:
        if case.get("tags") is None and "tags" in case:
            raise FixtureError(
                f"case {case.get('id')!r}: 'tags' must be a list of strings"
            )
        return []
    return normalize_tags(str(case.get("id", "?")), case["tags"])


def case_slices(case: dict[str, Any]) -> list[str]:
    """Slices a case belongs to; untagged cases form one slice."""
    tags = case_tags(case)
    return tags if tags else [UNTAGGED_SLICE]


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
        if "tags" in case:
            normalize_tags(case_id, case["tags"])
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
                "tags": case_tags(case),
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
        "slices": compute_slice_metrics(results),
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


def _budget_reasons(report: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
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
    return reasons



KNOWN_FAIL_REGISTRY_VERSION = 1


def _parse_iso_date(value: Any, where: str) -> date:
    if not isinstance(value, str):
        raise FixtureError(f"{where} must be an ISO date string (YYYY-MM-DD)")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise FixtureError(f"{where} must be an ISO date string (YYYY-MM-DD), got {value!r}") from None
    if parsed.isoformat() != value:
        raise FixtureError(f"{where} must be an ISO date string (YYYY-MM-DD), got {value!r}")
    return parsed


def load_known_fail_registry(data: Any) -> dict[str, Any]:
    """Validate an expected-fail registry, failing closed on any defect.

    Shape: ``{"version": 1, "known_failures": [{"case_id", "reason",
    "owner", "expires_on"}, ...]}``. Every entry needs a non-empty
    case id, reason, and owner plus an ISO expiry date; duplicate
    case ids and unknown keys are rejected so a typo cannot silently
    widen the exemption.
    """
    if not isinstance(data, dict):
        raise FixtureError("known-failure registry must be a JSON object")
    unknown = sorted(set(data) - {"version", "known_failures"})
    if unknown:
        raise FixtureError(f"known-failure registry has unknown keys: {', '.join(unknown)}")
    if data.get("version") != KNOWN_FAIL_REGISTRY_VERSION:
        raise FixtureError(
            f"known-failure registry version must be {KNOWN_FAIL_REGISTRY_VERSION}"
        )
    entries = data.get("known_failures")
    if not isinstance(entries, list):
        raise FixtureError("known-failure registry 'known_failures' must be a list")
    seen: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        where = f"known_failures[{index}]"
        if not isinstance(entry, dict):
            raise FixtureError(f"{where} must be an object")
        unknown = sorted(set(entry) - {"case_id", "reason", "owner", "expires_on"})
        if unknown:
            raise FixtureError(f"{where} has unknown keys: {', '.join(unknown)}")
        for field in ("case_id", "reason", "owner"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise FixtureError(f"{where}.{field} must be a non-empty string")
        case_id = entry["case_id"].strip()
        if case_id in seen:
            raise FixtureError(f"known-failure registry duplicates case {case_id!r}")
        seen.add(case_id)
        expires = _parse_iso_date(entry.get("expires_on"), f"{where}.expires_on")
        normalized.append(
            {
                "case_id": case_id,
                "reason": entry["reason"].strip(),
                "owner": entry["owner"].strip(),
                "expires_on": expires.isoformat(),
            }
        )
    normalized.sort(key=lambda e: e["case_id"])
    return {"version": KNOWN_FAIL_REGISTRY_VERSION, "known_failures": normalized}


def evaluate_known_failures(
    report: dict[str, Any],
    registry: dict[str, Any],
    today: date | None = None,
) -> dict[str, Any]:
    """Partition failures against the expected-fail registry.

    Three buckets: ``known_failures`` (registered, unexpired, still
    failing: visible, not blocking), ``new_failures`` (failing with
    no live registration, including expired registrations: blocking),
    and ``fixed`` (registered but now passing: named for cleanup).
    Registered ids absent from the run land in ``missing`` for
    cleanup too. An entry is live through its ``expires_on`` date
    inclusive and blocks again the day after, so no exemption is
    permanent. ``adjusted_score`` recomputes the weighted score with
    live known failures excluded; the report's raw score is untouched.
    """
    registry = load_known_fail_registry(registry)
    if today is None:
        today = date.today()
    results = {r["id"]: r for r in report["results"]}
    known: list[dict[str, Any]] = []
    fixed: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    expired: list[dict[str, Any]] = []
    live_ids: set[str] = set()
    for entry in registry["known_failures"]:
        case_id = entry["case_id"]
        is_expired = date.fromisoformat(entry["expires_on"]) < today
        result = results.get(case_id)
        if result is None:
            missing.append(entry)
        elif result["passed"]:
            fixed.append(entry)
        elif is_expired:
            expired.append(entry)
        else:
            known.append(entry)
            live_ids.add(case_id)
    new_failures = sorted(
        r["id"]
        for r in report["results"]
        if not r["passed"] and r["id"] not in live_ids
    )
    total_weight = sum(float(r.get("weight", 1)) for r in report["results"] if r["id"] not in live_ids)
    passed_weight = sum(
        float(r.get("weight", 1))
        for r in report["results"]
        if r["passed"] and r["id"] not in live_ids
    )
    adjusted = round(100.0 * passed_weight / total_weight, 2) if total_weight else 100.0
    return {
        "today": today.isoformat(),
        "registered": len(registry["known_failures"]),
        "known_failures": known,
        "new_failures": new_failures,
        "expired": expired,
        "fixed": fixed,
        "missing": missing,
        "cleanup": sorted(e["case_id"] for e in fixed + missing),
        "adjusted_score": adjusted,
        "blocking": bool(new_failures),
    }


def evaluate_gate(
    report: dict[str, Any],
    min_score: float = 100.0,
    min_slice_pass_rate: float = DEFAULT_MIN_SLICE_PASS_RATE,
    min_slice_samples: int = DEFAULT_MIN_SLICE_SAMPLES,
    known_failures: dict[str, Any] | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Gate a single run: score, critical cases, budgets, slices.

    The worst-slice gate runs even when the aggregate score clears
    ``min_score``: an adequately sampled slice below
    ``min_slice_pass_rate`` fails by name. Slice metrics are
    recomputed from the results so a stale or hand-edited ``slices``
    block in a saved report cannot weaken the gate.
    """
    reasons: list[str] = []
    known = (
        evaluate_known_failures(report, known_failures, today=today)
        if known_failures is not None
        else None
    )
    live_known = (
        {e["case_id"] for e in known["known_failures"]} if known else set()
    )
    gated_results = [r for r in report["results"] if r["id"] not in live_known]
    gated_score = known["adjusted_score"] if known else report["score"]
    if gated_score < min_score:
        label = "adjusted score" if known else "score"
        reasons.append(f"{label} {gated_score} below threshold {min_score}")
    for result in gated_results:
        if result["critical"] and not result["passed"]:
            reasons.append(f"critical case {result['id']!r} failed")
    if known:
        for case_id in known["new_failures"]:
            reasons.append(f"new failing case {case_id!r} is not in the known-failure registry")
        for entry in known["expired"]:
            reasons.append(
                f"known failure {entry['case_id']!r} expired on {entry['expires_on']} "
                f"(owner {entry['owner']}) and blocks again"
            )
    reasons.extend(_budget_reasons(report))
    slice_gate = evaluate_slice_gate(
        compute_slice_metrics(gated_results),
        min_pass_rate=min_slice_pass_rate,
        min_samples=min_slice_samples,
    )
    reasons.extend(slice_gate["reasons"])
    return {
        "passed": not reasons,
        "min_score": min_score,
        "min_slice_pass_rate": slice_gate["min_pass_rate"],
        "min_slice_samples": slice_gate["min_samples"],
        "slice_gate": slice_gate,
        "known_failures": known,
        "reasons": reasons,
    }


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
    diff["slice_drift"] = compare_slice_metrics(
        _report_slice_metrics(current), _report_slice_metrics(baseline)
    )
    return diff


WILSON_Z_95 = 1.96
DEFAULT_CRITICAL_LOWER = 0.8
DEFAULT_SUITE_LOWER = 0.8


def wilson_interval(
    passes: int, runs: int, z: float = WILSON_Z_95
) -> tuple[float, float]:
    """Wilson score interval for a binomial pass rate.

    Returns ``(low, high)`` clamped to ``[0, 1]``. The interval
    quantifies sampling uncertainty over the observed runs only; it
    does not prove the model's true pass probability. Invalid counts
    fail closed with ``FixtureError``.
    """
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise FixtureError("wilson interval: runs must be a positive integer")
    if isinstance(passes, bool) or not isinstance(passes, int) or not 0 <= passes <= runs:
        raise FixtureError("wilson interval: passes must be an integer in [0, runs]")
    if not _is_number(z) or not math.isfinite(float(z)) or float(z) <= 0:
        raise FixtureError("wilson interval: z must be a positive finite number")
    z = float(z)
    p = passes / runs
    z2 = z * z
    denom = 1.0 + z2 / runs
    centre = (p + z2 / (2.0 * runs)) / denom
    half = z * math.sqrt(p * (1.0 - p) / runs + z2 / (4.0 * runs * runs)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _validate_lower_threshold(name: str, value: Any) -> float:
    if not _is_number(value) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise FixtureError(f"{name} must be a number in [0, 1]")
    return float(value)


def _validate_slice_thresholds(
    min_pass_rate: Any, min_samples: Any
) -> tuple[float, int]:
    rate = _validate_lower_threshold("min_slice_pass_rate", min_pass_rate)
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise FixtureError("min_slice_samples must be a positive integer")
    return rate, min_samples


def _slice_metrics_from_entries(
    entries: list[tuple[str, list[str], int, int]], z: float
) -> dict[str, Any]:
    """Aggregate (case_id, slices, passes, trials) into slice metrics.

    A case with several tags contributes its outcome to every slice
    it belongs to, so slice sample sizes can sum to more than the
    case count; that overlap is the point of slice-based evaluation
    and is stated in the report rather than normalized away.
    """
    buckets: dict[str, dict[str, Any]] = {}
    for case_id, slices, passes, trials in entries:
        for name in slices:
            bucket = buckets.setdefault(
                name, {"n": 0, "passed": 0, "case_ids": []}
            )
            bucket["n"] += trials
            bucket["passed"] += passes
            if case_id not in bucket["case_ids"]:
                bucket["case_ids"].append(case_id)
    slices: dict[str, dict[str, Any]] = {}
    for name in sorted(buckets):
        bucket = buckets[name]
        low, high = wilson_interval(bucket["passed"], bucket["n"], z)
        slices[name] = {
            "n": bucket["n"],
            "passed": bucket["passed"],
            "failed": bucket["n"] - bucket["passed"],
            "pass_rate": round(bucket["passed"] / bucket["n"], 6),
            "wilson_low": round(low, 6),
            "wilson_high": round(high, 6),
            "case_ids": sorted(bucket["case_ids"]),
        }
    worst_slice = None
    if slices:
        # Lowest pass rate wins; ties break toward the larger sample
        # (more evidence of breakage), then by name for determinism.
        worst_slice = sorted(
            slices,
            key=lambda name: (
                slices[name]["pass_rate"],
                -slices[name]["n"],
                name,
            ),
        )[0]
    return {"z": float(z), "slices": slices, "worst_slice": worst_slice}


def compute_slice_metrics(
    results: list[dict[str, Any]], z: float = WILSON_Z_95
) -> dict[str, Any]:
    """Per-slice pass rates with Wilson intervals for one run.

    ``results`` is a run report's result list; each result's author
    tags name its slices and a result with no tags lands in the
    ``untagged`` slice. Malformed results or tags fail closed.
    """
    if not isinstance(results, list) or not results:
        raise FixtureError("slice metrics: results must be a non-empty list")
    entries: list[tuple[str, list[str], int, int]] = []
    for result in results:
        if not isinstance(result, dict):
            raise FixtureError("slice metrics: each result must be an object")
        case_id = result.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise FixtureError("slice metrics: each result needs a non-empty string 'id'")
        if not isinstance(result.get("passed"), bool):
            raise FixtureError(f"slice metrics: case {case_id!r} 'passed' must be a boolean")
        entries.append(
            (case_id, case_slices(result), 1 if result["passed"] else 0, 1)
        )
    return _slice_metrics_from_entries(entries, z)


def _report_slice_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Slice metrics for a saved report, recomputed from results.

    Reports saved before slice metrics existed carry no ``slices``
    block and their results carry no tags; recomputing puts every
    case in ``untagged`` rather than failing the comparison.
    """
    if isinstance(report, dict) and isinstance(report.get("results"), list):
        return compute_slice_metrics(report["results"])
    raise FixtureError("slice metrics: report must carry a 'results' list")


def _stats_slice_metrics(stats: dict[str, Any]) -> dict[str, Any]:
    """Pooled slice metrics from multi-run statistics cases."""
    slices = stats.get("slices")
    if isinstance(slices, dict) and isinstance(slices.get("slices"), dict):
        return slices
    entries = []
    for case in stats.get("cases", []):
        entries.append(
            (
                case["id"],
                case_slices(case),
                int(case["passes"]),
                int(case["runs"]),
            )
        )
    if not entries:
        raise FixtureError("slice metrics: statistics carry no cases")
    return _slice_metrics_from_entries(entries, float(stats.get("z", WILSON_Z_95)))


def evaluate_slice_gate(
    slice_metrics: dict[str, Any],
    min_pass_rate: float = DEFAULT_MIN_SLICE_PASS_RATE,
    min_samples: int = DEFAULT_MIN_SLICE_SAMPLES,
) -> dict[str, Any]:
    """Worst-slice gate over computed slice metrics.

    Every slice with at least ``min_samples`` samples must clear
    ``min_pass_rate`` (inclusive: exactly at the floor passes).
    Slices below the sample floor are named as insufficient and
    reported but not adjudicated, so a two-case slice cannot fail
    CI on noise and cannot hide either: it is printed by name.
    """
    rate, samples = _validate_slice_thresholds(min_pass_rate, min_samples)
    if not isinstance(slice_metrics, dict) or not isinstance(
        slice_metrics.get("slices"), dict
    ):
        raise FixtureError("slice gate: slice metrics must carry a 'slices' mapping")
    adjudicated: list[str] = []
    insufficient: list[dict[str, Any]] = []
    failing: list[str] = []
    reasons: list[str] = []
    for name in sorted(slice_metrics["slices"]):
        entry = slice_metrics["slices"][name]
        if entry["n"] < samples:
            insufficient.append(
                {"slice": name, "n": entry["n"], "pass_rate": entry["pass_rate"]}
            )
            continue
        adjudicated.append(name)
        if entry["pass_rate"] < rate:
            failing.append(name)
            reasons.append(
                f"worst-slice gate: slice {name!r} pass rate {entry['pass_rate']} "
                f"below {rate} ({entry['passed']}/{entry['n']} passed, "
                f"Wilson interval [{entry['wilson_low']}, {entry['wilson_high']}])"
            )
    return {
        "passed": not reasons,
        "min_pass_rate": rate,
        "min_samples": samples,
        "worst_slice": slice_metrics.get("worst_slice"),
        "adjudicated": adjudicated,
        "insufficient": insufficient,
        "failing": failing,
        "reasons": reasons,
    }


def compare_slice_metrics(
    current: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """Slice drift against a baseline: per-slice pass-rate deltas.

    A slice absent on one side reports a ``None`` delta rather than
    a fabricated movement, and is named in ``added_slices`` /
    ``removed_slices`` (same discipline as calibration drift).
    """
    for label, metrics in (("current", current), ("baseline", baseline)):
        if not isinstance(metrics, dict) or not isinstance(metrics.get("slices"), dict):
            raise FixtureError(
                f"slice drift: {label} metrics must carry a 'slices' mapping"
            )
    cur = current["slices"]
    base = baseline["slices"]
    per_slice: dict[str, dict[str, Any]] = {}
    for name in sorted(set(cur) | set(base)):
        cur_entry = cur.get(name)
        base_entry = base.get(name)
        per_slice[name] = {
            "current_pass_rate": cur_entry["pass_rate"] if cur_entry else None,
            "baseline_pass_rate": base_entry["pass_rate"] if base_entry else None,
            "pass_rate_delta": (
                round(cur_entry["pass_rate"] - base_entry["pass_rate"], 6)
                if cur_entry and base_entry
                else None
            ),
            "current_n": cur_entry["n"] if cur_entry else None,
            "baseline_n": base_entry["n"] if base_entry else None,
            "n_delta": (
                cur_entry["n"] - base_entry["n"] if cur_entry and base_entry else None
            ),
        }
    return {
        "per_slice": per_slice,
        "added_slices": sorted(set(cur) - set(base)),
        "removed_slices": sorted(set(base) - set(cur)),
    }


def _report_case_map(report: Any, where: str) -> dict[str, dict[str, Any]]:
    if not isinstance(report, dict) or not isinstance(report.get("results"), list):
        raise FixtureError(f"{where}: report must carry a 'results' list")
    cases: dict[str, dict[str, Any]] = {}
    for result in report["results"]:
        if not isinstance(result, dict):
            raise FixtureError(f"{where}: each result must be an object")
        case_id = result.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise FixtureError(f"{where}: each result needs a non-empty string 'id'")
        if case_id in cases:
            raise FixtureError(f"{where}: duplicate case id {case_id!r}")
        if not isinstance(result.get("passed"), bool):
            raise FixtureError(f"{where}: case {case_id!r} 'passed' must be a boolean")
        cases[case_id] = result
    if not cases:
        raise FixtureError(f"{where}: report carries no evaluated cases")
    return cases


def summarize_runs(
    reports: list[dict[str, Any]], z: float = WILSON_Z_95
) -> dict[str, Any]:
    """Pool N single-run reports into per-case pass-rate statistics.

    Every run must evaluate the same suite and the same case ids with
    the same kind/critical/weight per case; pooling runs of different
    suites would fabricate a pass rate, so any mismatch fails closed.
    The suite lower bound is the weight-weighted mean of per-case
    Wilson lower bounds (reported separately for non-critical cases,
    which the gate judges as a suite). It is a weighted summary of
    per-case intervals, not a pooled binomial interval.
    """
    if not isinstance(reports, list) or not reports:
        raise FixtureError("summarize_runs: reports must be a non-empty list")
    if not _is_number(z) or not math.isfinite(float(z)) or float(z) <= 0:
        raise FixtureError("summarize_runs: z must be a positive finite number")
    z = float(z)
    maps = [_report_case_map(report, f"run {index + 1}") for index, report in enumerate(reports)]
    suites = {report.get("suite", "unnamed-suite") for report in reports}
    if len(suites) != 1:
        raise FixtureError(f"summarize_runs: runs cover different suites: {sorted(suites)}")
    reference_ids = set(maps[0])
    for index, case_map in enumerate(maps[1:], start=2):
        if set(case_map) != reference_ids:
            missing = sorted(reference_ids - set(case_map))
            extra = sorted(set(case_map) - reference_ids)
            raise FixtureError(
                f"summarize_runs: run {index} case set differs (missing {missing}, extra {extra})"
            )
    runs = len(reports)
    cases: list[dict[str, Any]] = []
    unstable: list[str] = []
    stable_fail: list[str] = []
    weighted_passes = 0.0
    weighted_trials = 0.0
    lower_weighted_sum = 0.0
    lower_weight_total = 0.0
    noncritical_lower_sum = 0.0
    noncritical_weight_total = 0.0
    for case_id in sorted(reference_ids):
        first = maps[0][case_id]
        kind = first.get("kind")
        critical = bool(first.get("critical", False))
        weight = float(first.get("weight", 1))
        tags = case_tags(first)
        for index, case_map in enumerate(maps[1:], start=2):
            other = case_map[case_id]
            if (
                other.get("kind") != kind
                or bool(other.get("critical", False)) != critical
                or float(other.get("weight", 1)) != weight
                or case_tags(other) != tags
            ):
                raise FixtureError(
                    f"summarize_runs: case {case_id!r} kind/critical/weight/tags differs in run {index}"
                )
        passes = sum(1 for case_map in maps if case_map[case_id]["passed"])
        low, high = wilson_interval(passes, runs, z)
        if passes == runs:
            verdict = "stable-pass"
        elif passes == 0:
            verdict = "stable-fail"
            stable_fail.append(case_id)
        else:
            verdict = "unstable"
            unstable.append(case_id)
        cases.append(
            {
                "id": case_id,
                "kind": kind,
                "critical": critical,
                "weight": weight,
                "tags": tags,
                "passes": passes,
                "runs": runs,
                "pass_rate": round(passes / runs, 6),
                "wilson_low": round(low, 6),
                "wilson_high": round(high, 6),
                "verdict": verdict,
            }
        )
        weighted_passes += weight * passes
        weighted_trials += weight * runs
        lower_weighted_sum += weight * low
        lower_weight_total += weight
        if not critical:
            noncritical_lower_sum += weight * low
            noncritical_weight_total += weight
    stats: dict[str, Any] = {
        "suite": reports[0].get("suite", "unnamed-suite"),
        "runs": runs,
        "single_run": runs == 1,
        "z": z,
        "cases": cases,
        "suite_pass_rate": round(weighted_passes / weighted_trials, 6) if weighted_trials else 0.0,
        "suite_lower": round(lower_weighted_sum / lower_weight_total, 6) if lower_weight_total else 0.0,
        "noncritical_lower": (
            round(noncritical_lower_sum / noncritical_weight_total, 6)
            if noncritical_weight_total
            else None
        ),
        "unstable": unstable,
        "stable_fail": stable_fail,
        # Pooled slice aggregation: each case contributes its passes
        # over all runs to every slice it is tagged into, so a slice
        # sample size counts case-runs, not distinct cases.
        "slices": _slice_metrics_from_entries(
            [
                (
                    case["id"],
                    case["tags"] if case["tags"] else [UNTAGGED_SLICE],
                    case["passes"],
                    case["runs"],
                )
                for case in cases
            ],
            z,
        ),
        "per_run": [
            {
                "score": report.get("score"),
                "passed": report.get("passed"),
                "failed": report.get("failed"),
                "content_hash": report.get("content_hash"),
            }
            for report in reports
        ],
    }
    stats["content_hash"] = content_hash(stats)
    return stats


def paired_comparison(
    current: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """Paired per-case comparison of two multi-run summaries.

    A case is significantly degraded when its whole current Wilson
    interval sits below the baseline interval (``current_high <
    baseline_low``); touching intervals count as inconclusive, which
    keeps the comparison conservative. Both summaries must use the
    same ``z`` or the intervals are not comparable.
    """
    for label, stats in (("current", current), ("baseline", baseline)):
        if not isinstance(stats, dict) or not isinstance(stats.get("cases"), list):
            raise FixtureError(f"paired comparison: {label} statistics must carry a 'cases' list")
    if float(current.get("z", WILSON_Z_95)) != float(baseline.get("z", WILSON_Z_95)):
        raise FixtureError("paired comparison: z differs between current and baseline")
    cur = {case["id"]: case for case in current["cases"]}
    base = {case["id"]: case for case in baseline["cases"]}
    per_case: list[dict[str, Any]] = []
    degraded: list[str] = []
    improved: list[str] = []
    inconclusive: list[str] = []
    for case_id in sorted(set(cur) & set(base)):
        cur_case = cur[case_id]
        base_case = base[case_id]
        if cur_case["wilson_high"] < base_case["wilson_low"]:
            verdict = "degraded"
            degraded.append(case_id)
        elif cur_case["wilson_low"] > base_case["wilson_high"]:
            verdict = "improved"
            improved.append(case_id)
        else:
            verdict = "inconclusive"
            inconclusive.append(case_id)
        per_case.append(
            {
                "id": case_id,
                "critical": bool(cur_case.get("critical", False)),
                "current_pass_rate": cur_case["pass_rate"],
                "baseline_pass_rate": base_case["pass_rate"],
                "pass_rate_delta": round(cur_case["pass_rate"] - base_case["pass_rate"], 6),
                "current_interval": [cur_case["wilson_low"], cur_case["wilson_high"]],
                "baseline_interval": [base_case["wilson_low"], base_case["wilson_high"]],
                "verdict": verdict,
            }
        )
    return {
        "per_case": per_case,
        "degraded": degraded,
        "improved": improved,
        "inconclusive": inconclusive,
        "added": sorted(set(cur) - set(base)),
        "removed": sorted(set(base) - set(cur)),
        "slice_drift": compare_slice_metrics(
            _stats_slice_metrics(current), _stats_slice_metrics(baseline)
        ),
    }


def _paired_reasons(paired: dict[str, Any] | None) -> list[str]:
    if not paired:
        return []
    by_id = {entry["id"]: entry for entry in paired["per_case"]}
    reasons: list[str] = []
    for case_id in paired["degraded"]:
        entry = by_id[case_id]
        reasons.append(
            f"paired regression: case {case_id!r} pass rate {entry['current_pass_rate']} "
            f"vs baseline {entry['baseline_pass_rate']} (Wilson intervals disjoint)"
        )
    return reasons


def evaluate_statistical_gate(
    stats: dict[str, Any],
    run_reports: list[dict[str, Any]] | None = None,
    min_score: float = 100.0,
    critical_lower: float = DEFAULT_CRITICAL_LOWER,
    suite_lower: float = DEFAULT_SUITE_LOWER,
    paired: dict[str, Any] | None = None,
    min_slice_pass_rate: float = DEFAULT_MIN_SLICE_PASS_RATE,
    min_slice_samples: int = DEFAULT_MIN_SLICE_SAMPLES,
) -> dict[str, Any]:
    """Gate a multi-run summary.

    With one run the gate degenerates to the legacy single-run gate
    (score threshold, critical failures, budgets, worst-slice gate);
    the returned dict declares ``single_run: true``. With two or
    more runs, critical cases must clear ``critical_lower`` on
    their Wilson lower bound, the non-critical weighted lower
    bound must clear ``suite_lower``, every run's budget caps
    still apply, paired regressions against a baseline fail by
    name, and the worst-slice gate judges the pooled per-slice pass
    rates. Threshold comparisons are inclusive: a bound exactly at
    the threshold passes.
    """
    critical_lower = _validate_lower_threshold("critical_lower", critical_lower)
    suite_lower = _validate_lower_threshold("suite_lower", suite_lower)
    _validate_slice_thresholds(min_slice_pass_rate, min_slice_samples)
    if stats.get("single_run"):
        if not run_reports or len(run_reports) != 1:
            raise FixtureError(
                "statistical gate: single-run statistics require the one run report"
            )
        legacy = evaluate_gate(
            run_reports[0],
            min_score=min_score,
            min_slice_pass_rate=min_slice_pass_rate,
            min_slice_samples=min_slice_samples,
        )
        reasons = list(legacy["reasons"]) + _paired_reasons(paired)
        return {
            "passed": not reasons,
            "min_score": min_score,
            "critical_lower": critical_lower,
            "suite_lower": suite_lower,
            "min_slice_pass_rate": legacy["min_slice_pass_rate"],
            "min_slice_samples": legacy["min_slice_samples"],
            "slice_gate": legacy["slice_gate"],
            "single_run": True,
            "reasons": reasons,
        }
    reasons: list[str] = []
    for case in stats["cases"]:
        if case["critical"] and case["wilson_low"] < critical_lower:
            reasons.append(
                f"critical case {case['id']!r} Wilson lower bound {case['wilson_low']} "
                f"below {critical_lower} ({case['passes']}/{case['runs']} passes, {case['verdict']})"
            )
    noncritical_lower = stats.get("noncritical_lower")
    if noncritical_lower is not None and noncritical_lower < suite_lower:
        unstable_noncritical = [
            case["id"]
            for case in stats["cases"]
            if not case["critical"] and case["verdict"] == "unstable"
        ]
        detail = (
            f"; unstable non-critical cases: {', '.join(unstable_noncritical)}"
            if unstable_noncritical
            else ""
        )
        reasons.append(
            f"non-critical suite Wilson lower bound {noncritical_lower} "
            f"below {suite_lower}{detail}"
        )
    for index, report in enumerate(run_reports or [], start=1):
        for reason in _budget_reasons(report):
            reasons.append(f"run {index}: {reason}")
    reasons.extend(_paired_reasons(paired))
    slice_gate = evaluate_slice_gate(
        _stats_slice_metrics(stats),
        min_pass_rate=min_slice_pass_rate,
        min_samples=min_slice_samples,
    )
    reasons.extend(slice_gate["reasons"])
    return {
        "passed": not reasons,
        "min_score": min_score,
        "critical_lower": critical_lower,
        "suite_lower": suite_lower,
        "min_slice_pass_rate": slice_gate["min_pass_rate"],
        "min_slice_samples": slice_gate["min_samples"],
        "slice_gate": slice_gate,
        "single_run": False,
        "reasons": reasons,
    }


def run_multi_evals(
    datasets: list[dict[str, Any]],
    sample_size: int | None = None,
    replay: bool = False,
    recorded_store: dict[str, Any] | None = None,
    min_score: float = 100.0,
    critical_lower: float = DEFAULT_CRITICAL_LOWER,
    suite_lower: float = DEFAULT_SUITE_LOWER,
    baseline_stats: dict[str, Any] | None = None,
    z: float = WILSON_Z_95,
    min_slice_pass_rate: float = DEFAULT_MIN_SLICE_PASS_RATE,
    min_slice_samples: int = DEFAULT_MIN_SLICE_SAMPLES,
) -> dict[str, Any]:
    """Run the suite once per dataset and gate on pooled statistics.

    Each dataset is one run of the same suite (for example N recorded
    variants of the same requests). Sampling and replay options apply
    to every run identically. Returns the statistics, the statistical
    gate, the paired comparison (when a baseline is given), and the
    full per-run reports for audit.
    """
    if not isinstance(datasets, list) or not datasets:
        raise FixtureError("run_multi_evals: datasets must be a non-empty list")
    reports = [
        run_evals(
            data,
            sample_size=sample_size,
            replay=replay,
            recorded_store=recorded_store,
        )
        for data in datasets
    ]
    stats = summarize_runs(reports, z=z)
    paired = paired_comparison(stats, baseline_stats) if baseline_stats is not None else None
    gate = evaluate_statistical_gate(
        stats,
        run_reports=reports,
        min_score=min_score,
        critical_lower=critical_lower,
        suite_lower=suite_lower,
        paired=paired,
        min_slice_pass_rate=min_slice_pass_rate,
        min_slice_samples=min_slice_samples,
    )
    return {"statistics": stats, "gate": gate, "paired": paired, "runs": reports}


def load_baseline_stats(data: Any) -> dict[str, Any]:
    """Load baseline statistics from a saved payload.

    Accepts a multi-run payload (``{"statistics": {...}}``), a bare
    statistics dict, or a single-run report/payload, which is pooled
    as a one-run baseline. Anything else fails closed.
    """
    if isinstance(data, dict) and isinstance(data.get("statistics"), dict):
        stats = data["statistics"]
        if not isinstance(stats.get("cases"), list):
            raise FixtureError("baseline statistics must carry a 'cases' list")
        return stats
    if isinstance(data, dict) and isinstance(data.get("cases"), list) and "suite_pass_rate" in data:
        return data
    if isinstance(data, dict) and isinstance(data.get("report"), dict):
        return summarize_runs([data["report"]])
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        return summarize_runs([data])
    raise FixtureError("baseline file carries neither statistics nor a run report")


DEFAULT_MIN_KAPPA = 0.6
DEFAULT_MIN_AGREEMENT = 0.8
DEFAULT_MIN_CALIBRATION_SAMPLES = 10
CALIBRATION_CASE_KEYS = ("id", "human_label", "judge_label", "judge_rationale", "request", "request_hash")


def validate_calibration_dataset(data: Any) -> dict[str, Any]:
    """Validate a judge-calibration dataset. Fail closed.

    Shape: ``{"judge": <optional name>, "cases": [{"id",
    "human_label", "judge_label", optional "judge_rationale",
    optional "request" / "request_hash"}]}``. When a case carries a
    ``request``, its hash follows the recorded-response discipline
    (sha256 of canonical JSON); a declared ``request_hash`` that
    disagrees with the request is rejected, so a verdict can never
    be silently re-attached to a different request. Labels are
    arbitrary non-empty strings (binary or multi-label).
    """
    if not isinstance(data, dict):
        raise FixtureError("calibration root must be a JSON object")
    judge = data.get("judge")
    if judge is not None and (not isinstance(judge, str) or not judge):
        raise FixtureError("calibration 'judge' must be a non-empty string when present")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise FixtureError("calibration must carry a non-empty 'cases' list")
    seen: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise FixtureError("each calibration case must be an object")
        for key in case:
            if key not in CALIBRATION_CASE_KEYS:
                raise FixtureError(f"calibration case: unknown key {key!r}")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise FixtureError("each calibration case needs a non-empty string 'id'")
        if case_id in seen:
            raise FixtureError(f"duplicate calibration case id {case_id!r}")
        seen.add(case_id)
        for field in ("human_label", "judge_label"):
            value = case.get(field)
            if not isinstance(value, str) or not value:
                raise FixtureError(
                    f"calibration case {case_id!r}: {field!r} must be a non-empty string"
                )
        rationale = case.get("judge_rationale")
        if rationale is not None and not isinstance(rationale, str):
            raise FixtureError(
                f"calibration case {case_id!r}: 'judge_rationale' must be a string"
            )
        declared = case.get("request_hash")
        if declared is not None and (
            not isinstance(declared, str)
            or len(declared) != 64
            or any(ch not in "0123456789abcdef" for ch in declared)
        ):
            raise FixtureError(
                f"calibration case {case_id!r}: 'request_hash' is not a sha256 request hash"
            )
        if "request" in case and declared is not None:
            if request_hash(case["request"]) != declared:
                raise FixtureError(
                    f"calibration case {case_id!r}: request_hash does not match request"
                )
    return data


def cohens_kappa(confusion: dict[str, dict[str, int]], labels: list[str]) -> float:
    """Cohen's kappa from a human-row / judge-column confusion matrix.

    kappa = (po - pe) / (1 - pe), where po is observed agreement and
    pe is the agreement expected from the two marginal label
    distributions. Perfect agreement on a single label (pe == 1)
    is defined as kappa 1.0.
    """
    total = sum(confusion[h][j] for h in labels for j in labels)
    if total < 1:
        raise FixtureError("cohens_kappa: confusion matrix carries no cases")
    observed = sum(confusion[label][label] for label in labels) / total
    expected = 0.0
    for label in labels:
        human_marginal = sum(confusion[label][j] for j in labels)
        judge_marginal = sum(confusion[h][label] for h in labels)
        expected += (human_marginal / total) * (judge_marginal / total)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def compute_calibration(data: dict[str, Any]) -> dict[str, Any]:
    """Score recorded judge verdicts against human labels.

    Returns agreement rate, Cohen's kappa, the full confusion matrix
    (human rows, judge columns, zero-filled over the sorted label
    set), and per-label support / predicted / precision / recall /
    F1. Precision or recall is ``None`` when its denominator is
    zero rather than a fabricated 0 or 1. The result carries a
    content hash like every other report in this harness.
    """
    validate_calibration_dataset(data)
    cases = data["cases"]
    labels = sorted({c["human_label"] for c in cases} | {c["judge_label"] for c in cases})
    confusion: dict[str, dict[str, int]] = {
        human: {judge: 0 for judge in labels} for human in labels
    }
    disagreements: list[str] = []
    for case in cases:
        confusion[case["human_label"]][case["judge_label"]] += 1
        if case["human_label"] != case["judge_label"]:
            disagreements.append(case["id"])
    total = len(cases)
    agreed = total - len(disagreements)
    per_label: dict[str, dict[str, Any]] = {}
    for label in labels:
        support = sum(confusion[label][j] for j in labels)
        predicted = sum(confusion[h][label] for h in labels)
        true_positive = confusion[label][label]
        precision = round(true_positive / predicted, 6) if predicted else None
        recall = round(true_positive / support, 6) if support else None
        if precision is None or recall is None or precision + recall == 0:
            f1 = None if (precision is None or recall is None) else 0.0
        else:
            f1 = round(2 * precision * recall / (precision + recall), 6)
        per_label[label] = {
            "support": support,
            "predicted": predicted,
            "true_positive": true_positive,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    # Worst labels first: lowest recall, then lowest precision;
    # a label never seen by humans (recall None) ranks last.
    worst_labels = sorted(
        labels,
        key=lambda label: (
            per_label[label]["recall"] is None,
            per_label[label]["recall"] if per_label[label]["recall"] is not None else 0.0,
            per_label[label]["precision"] if per_label[label]["precision"] is not None else 0.0,
            label,
        ),
    )
    calibration: dict[str, Any] = {
        "judge": data.get("judge"),
        "samples": total,
        "labels": labels,
        "agreement": round(agreed / total, 6),
        "agreed": agreed,
        "disagreed": len(disagreements),
        "disagreement_ids": sorted(disagreements),
        "kappa": round(cohens_kappa(confusion, labels), 6),
        "confusion": confusion,
        "per_label": per_label,
        "worst_labels": worst_labels,
    }
    calibration["content_hash"] = content_hash(calibration)
    return calibration


def evaluate_calibration_gate(
    calibration: dict[str, Any],
    min_kappa: float = DEFAULT_MIN_KAPPA,
    min_agreement: float = DEFAULT_MIN_AGREEMENT,
    min_samples: int = DEFAULT_MIN_CALIBRATION_SAMPLES,
) -> dict[str, Any]:
    """Gate judge trust on kappa, agreement, and sample-size floors.

    All three floors are inclusive (exactly at a floor passes).
    Too few samples fails closed by name: a kappa computed on a
    handful of labels is not evidence the judge can be trusted.
    Failures name the worst labels (lowest human-label recall) so
    the fix targets the label the judge actually misses.
    """
    if not _is_number(min_kappa) or not math.isfinite(float(min_kappa)) or not -1.0 <= float(min_kappa) <= 1.0:
        raise FixtureError("min_kappa must be a number in [-1, 1]")
    min_agreement = _validate_lower_threshold("min_agreement", min_agreement)
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise FixtureError("min_samples must be a positive integer")
    min_kappa = float(min_kappa)
    reasons: list[str] = []
    if calibration["samples"] < min_samples:
        reasons.append(
            f"calibration samples {calibration['samples']} below minimum {min_samples}: "
            "too few human labels to trust the judge"
        )
    if calibration["kappa"] < min_kappa:
        reasons.append(
            f"judge Cohen's kappa {calibration['kappa']} below {min_kappa}"
        )
    if calibration["agreement"] < min_agreement:
        reasons.append(
            f"judge agreement {calibration['agreement']} below {min_agreement} "
            f"({calibration['agreed']}/{calibration['samples']} labels match)"
        )
    if reasons:
        worst = [
            label
            for label in calibration["worst_labels"]
            if calibration["per_label"][label]["recall"] is not None
            and calibration["per_label"][label]["recall"] < 1.0
        ][:3]
        for label in worst:
            entry = calibration["per_label"][label]
            reasons.append(
                f"worst label {label!r}: recall {entry['recall']} "
                f"({entry['true_positive']}/{entry['support']} human-labelled cases caught), "
                f"precision {entry['precision']}"
            )
    return {
        "passed": not reasons,
        "min_kappa": min_kappa,
        "min_agreement": min_agreement,
        "min_samples": min_samples,
        "reasons": reasons,
    }


def load_calibration_baseline(data: Any) -> dict[str, Any]:
    """Load a baseline calibration from a saved payload.

    Accepts a payload carrying ``{"calibration": {...}}``, a bare
    calibration result, or a raw calibration dataset (scored on
    load). Anything else fails closed.
    """
    if isinstance(data, dict) and isinstance(data.get("calibration"), dict):
        calibration = data["calibration"]
    elif isinstance(data, dict) and "kappa" in data and "confusion" in data:
        calibration = data
    elif isinstance(data, dict) and isinstance(data.get("cases"), list):
        return compute_calibration(data)
    else:
        raise FixtureError("calibration baseline carries neither a calibration nor a dataset")
    for field in ("samples", "agreement", "kappa", "per_label"):
        if field not in calibration:
            raise FixtureError(f"calibration baseline is missing {field!r}")
    return calibration


def compare_calibration(
    current: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """Drift of a calibration against the previous baseline.

    Reports kappa / agreement deltas and per-label recall deltas
    over the union of labels; a label absent on one side reports a
    ``None`` delta rather than a fabricated movement.
    """
    labels = sorted(set(current["per_label"]) | set(baseline["per_label"]))
    recall_deltas: dict[str, float | None] = {}
    for label in labels:
        cur = current["per_label"].get(label, {}).get("recall")
        base = baseline["per_label"].get(label, {}).get("recall")
        recall_deltas[label] = (
            round(cur - base, 6) if cur is not None and base is not None else None
        )
    return {
        "kappa_delta": round(current["kappa"] - baseline["kappa"], 6),
        "agreement_delta": round(current["agreement"] - baseline["agreement"], 6),
        "samples_delta": current["samples"] - baseline["samples"],
        "recall_deltas": recall_deltas,
        "added_labels": sorted(set(current["per_label"]) - set(baseline["per_label"])),
        "removed_labels": sorted(set(baseline["per_label"]) - set(current["per_label"])),
    }


def render_calibration_markdown(
    calibration: dict[str, Any],
    gate: dict[str, Any] | None = None,
    drift: dict[str, Any] | None = None,
) -> str:
    lines = ["## LLM-as-judge calibration", ""]
    if calibration.get("judge"):
        lines.append(f"- Judge: {calibration['judge']} (recorded verdicts; no live judge call)")
    lines.append(f"- Samples: {calibration['samples']} human-labelled cases")
    lines.append(
        f"- Agreement: {calibration['agreement']} "
        f"({calibration['agreed']}/{calibration['samples']} labels match)"
    )
    lines.append(f"- Cohen's kappa: {calibration['kappa']}")
    if gate is not None:
        verdict = "PASS" if gate["passed"] else "FAIL"
        lines.append(
            f"- Calibration gate (kappa >= {gate['min_kappa']}, "
            f"agreement >= {gate['min_agreement']}, "
            f"samples >= {gate['min_samples']}): **{verdict}**"
        )
        for reason in gate["reasons"]:
            lines.append(f"  - {reason}")
    labels = calibration["labels"]
    lines += ["", "Confusion matrix (rows: human label, columns: judge label):", ""]
    lines.append("| Human \\ Judge | " + " | ".join(labels) + " |")
    lines.append("|---|" + "---|" * len(labels))
    for human in labels:
        row = " | ".join(str(calibration["confusion"][human][judge]) for judge in labels)
        lines.append(f"| {human} | {row} |")
    lines += [
        "",
        "| Label | Support | Predicted | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for label in labels:
        entry = calibration["per_label"][label]
        lines.append(
            f"| {label} | {entry['support']} | {entry['predicted']} "
            f"| {entry['precision']} | {entry['recall']} | {entry['f1']} |"
        )
    if drift is not None:
        lines += [
            "",
            "### Drift vs previous calibration baseline",
            "",
            f"- Kappa delta: {drift['kappa_delta']}",
            f"- Agreement delta: {drift['agreement_delta']}",
            f"- Samples delta: {drift['samples_delta']}",
        ]
        for label in sorted(drift["recall_deltas"]):
            lines.append(f"- Recall delta {label!r}: {drift['recall_deltas'][label]}")
        if drift["added_labels"]:
            lines.append(f"- Added labels: {', '.join(drift['added_labels'])}")
        if drift["removed_labels"]:
            lines.append(f"- Removed labels: {', '.join(drift['removed_labels'])}")
    lines += [
        "",
        "Calibration proves agreement between the recorded judge verdicts "
        "and this batch of human labels; it does not prove the human "
        "labels themselves are correct.",
    ]
    return "\n".join(lines)


def render_slice_markdown(
    slice_metrics: dict[str, Any],
    slice_gate: dict[str, Any] | None = None,
    drift: dict[str, Any] | None = None,
) -> str:
    lines = ["## Slice metrics", ""]
    lines.append(
        "Slices are author-labelled case tags, not automatic clusters; "
        "untagged cases form the `untagged` slice. A case with several "
        "tags counts toward each of its slices."
    )
    if slice_metrics.get("worst_slice") is not None:
        worst = slice_metrics["slices"][slice_metrics["worst_slice"]]
        lines.append(
            f"- Worst slice: {slice_metrics['worst_slice']!r} "
            f"(pass rate {worst['pass_rate']}, {worst['passed']}/{worst['n']})"
        )
    if slice_gate is not None:
        verdict = "PASS" if slice_gate["passed"] else "FAIL"
        lines.append(
            f"- Worst-slice gate (pass rate >= {slice_gate['min_pass_rate']} "
            f"for slices with >= {slice_gate['min_samples']} samples): **{verdict}**"
        )
        for reason in slice_gate["reasons"]:
            lines.append(f"  - {reason}")
        for entry in slice_gate["insufficient"]:
            lines.append(
                f"  - slice {entry['slice']!r} not adjudicated: "
                f"{entry['n']} sample(s) below minimum {slice_gate['min_samples']} "
                f"(pass rate {entry['pass_rate']})"
            )
    lines += [
        "",
        "| Slice | Passed | Pass rate | Wilson interval | Cases |",
        "|---|---|---|---|---|",
    ]
    for name in sorted(slice_metrics["slices"]):
        entry = slice_metrics["slices"][name]
        lines.append(
            f"| {name} | {entry['passed']}/{entry['n']} | {entry['pass_rate']} "
            f"| [{entry['wilson_low']}, {entry['wilson_high']}] "
            f"| {', '.join(entry['case_ids'])} |"
        )
    if drift is not None:
        lines += ["", "### Slice drift vs baseline", ""]
        for name in sorted(drift["per_slice"]):
            entry = drift["per_slice"][name]
            lines.append(
                f"- {name!r}: pass rate {entry['baseline_pass_rate']} -> "
                f"{entry['current_pass_rate']} (delta {entry['pass_rate_delta']}, "
                f"n {entry['baseline_n']} -> {entry['current_n']})"
            )
        if drift["added_slices"]:
            lines.append(f"- Added slices: {', '.join(drift['added_slices'])}")
        if drift["removed_slices"]:
            lines.append(f"- Removed slices: {', '.join(drift['removed_slices'])}")
    return "\n".join(lines)


def render_statistics_markdown(
    stats: dict[str, Any],
    gate: dict[str, Any] | None = None,
    paired: dict[str, Any] | None = None,
) -> str:
    lines = ["## Multi-run statistics", ""]
    if stats.get("single_run"):
        lines.append(
            "- Single run (N=1): statistics are reported for transparency; "
            "the gate is the legacy single-run gate."
        )
    lines.append(f"- Runs pooled: {stats['runs']} (Wilson z={stats['z']})")
    lines.append(f"- Suite pass rate: {stats['suite_pass_rate']}")
    lines.append(f"- Suite Wilson lower bound (weighted): {stats['suite_lower']}")
    if stats.get("noncritical_lower") is not None:
        lines.append(f"- Non-critical Wilson lower bound (weighted): {stats['noncritical_lower']}")
    unstable = ", ".join(stats["unstable"]) if stats["unstable"] else "(none)"
    lines.append(f"- Unstable cases: {unstable}")
    if gate is not None:
        verdict = "PASS" if gate["passed"] else "FAIL"
        lines.append(
            f"- Statistical gate (critical lower >= {gate['critical_lower']}, "
            f"suite lower >= {gate['suite_lower']}): **{verdict}**"
        )
        for reason in gate["reasons"]:
            lines.append(f"  - {reason}")
    lines += [
        "",
        "| Case | Passes | Pass rate | Wilson interval | Verdict |",
        "|---|---|---|---|---|",
    ]
    for case in stats["cases"]:
        label = case["id"] + (" (critical)" if case["critical"] else "")
        lines.append(
            f"| {label} | {case['passes']}/{case['runs']} | {case['pass_rate']} "
            f"| [{case['wilson_low']}, {case['wilson_high']}] | {case['verdict']} |"
        )
    if paired is not None:
        lines += ["", "### Paired baseline comparison", ""]
        for key in ("degraded", "improved", "inconclusive", "added", "removed"):
            joined = ", ".join(paired[key]) if paired[key] else "(none)"
            lines.append(f"- {key}: {joined}")
        for entry in paired["per_case"]:
            if entry["verdict"] != "inconclusive":
                lines.append(
                    f"- {entry['id']}: {entry['verdict']} "
                    f"({entry['baseline_pass_rate']} -> {entry['current_pass_rate']}, "
                    f"delta {entry['pass_rate_delta']})"
                )
    slice_drift = paired.get("slice_drift") if paired is not None else None
    lines += [
        "",
        render_slice_markdown(
            _stats_slice_metrics(stats),
            gate.get("slice_gate") if gate is not None else None,
            slice_drift,
        ),
        "",
        "Pooled slice sample sizes count case-runs across the pooled "
        "runs, not distinct cases.",
        "",
        "Wilson intervals quantify sampling uncertainty over the observed "
        "runs only; they do not prove the model's true pass probability.",
    ]
    return "\n".join(lines)


def render_multi_markdown(
    stats: dict[str, Any],
    gate: dict[str, Any],
    paired: dict[str, Any] | None = None,
) -> str:
    verdict = "PASS" if gate["passed"] else "FAIL"
    lines = [
        f"# Multi-run eval report: {stats['suite']}",
        "",
        f"- Runs: {stats['runs']}",
        f"- Gate: **{verdict}**",
        f"- Statistics content hash: `{stats['content_hash']}`",
        "",
        "## Per-run scores",
        "",
    ]
    for index, run in enumerate(stats["per_run"], start=1):
        lines.append(
            f"- run {index}: score {run['score']} "
            f"({run['passed']} passed, {run['failed']} failed, hash `{run['content_hash']}`)"
        )
    lines += ["", render_statistics_markdown(stats, gate, paired), ""]
    lines.append("Replayed from recorded fixtures. No live model calls were made.")
    lines.append("")
    return "\n".join(lines)


def render_known_failures_markdown(known: dict[str, Any] | None) -> str:
    if known is None:
        return ""
    lines = [
        "## Known-failure baseline",
        "",
        f"Registered: {known['registered']} · still failing (not blocking): "
        f"{len(known['known_failures'])} · new failures (blocking): "
        f"{len(known['new_failures'])} · expired (blocking): "
        f"{len(known['expired'])} · adjusted score: {known['adjusted_score']}",
        "",
    ]
    for entry in known["known_failures"]:
        lines.append(
            f"- known failure `{entry['case_id']}` (owner {entry['owner']}, "
            f"expires {entry['expires_on']}): {entry['reason']}"
        )
    for case_id in known["new_failures"]:
        lines.append(f"- NEW failure `{case_id}`: not in the registry, blocks the gate")
    for entry in known["expired"]:
        lines.append(
            f"- EXPIRED known failure `{entry['case_id']}` (expired "
            f"{entry['expires_on']}, owner {entry['owner']}): blocks again"
        )
    for case_id in known["cleanup"]:
        lines.append(
            f"- cleanup: `{case_id}` is registered but no longer failing; "
            "remove it from the registry"
        )
    if known["registered"] == 0:
        lines.append("- registry is empty; every failure blocks")
    return "\n".join(lines) + "\n"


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
    lines += [
        "",
        render_slice_markdown(
            _report_slice_metrics(report),
            gate.get("slice_gate") if gate is not None else None,
            diff.get("slice_drift") if diff is not None else None,
        ),
    ]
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


def _apply_budget_overrides(data: dict[str, Any], args: argparse.Namespace) -> None:
    if args.max_p95_latency_ms is not None or args.max_total_cost is not None:
        budgets = dict(data.get("budgets") or {})
        if args.max_p95_latency_ms is not None:
            budgets["max_p95_latency_ms"] = args.max_p95_latency_ms
        if args.max_total_cost is not None:
            budgets["max_total_cost"] = args.max_total_cost
        data["budgets"] = budgets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic AI evals harness")
    parser.add_argument("--fixtures", default=None, help="Fixture JSON path (optional with --calibration)")
    parser.add_argument("--min-score", type=float, default=100.0)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument(
        "--baseline",
        default=None,
        help="Baseline report JSON path (single-run diff; in multi-run mode, baseline statistics source)",
    )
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
    parser.add_argument(
        "--extra-run-fixtures",
        nargs="*",
        default=[],
        metavar="PATH",
        help="Additional fixture files, one per extra run of the same suite (multi-run statistics)",
    )
    parser.add_argument(
        "--baseline-stats",
        default=None,
        help="Baseline statistics JSON path for paired comparison (multi-run mode)",
    )
    parser.add_argument("--critical-lower", type=float, default=DEFAULT_CRITICAL_LOWER)
    parser.add_argument("--suite-lower", type=float, default=DEFAULT_SUITE_LOWER)
    parser.add_argument("--wilson-z", type=float, default=WILSON_Z_95)
    parser.add_argument(
        "--min-slice-pass-rate",
        type=float,
        default=DEFAULT_MIN_SLICE_PASS_RATE,
        help="Worst-slice gate: minimum pass rate for an adjudicated slice",
    )
    parser.add_argument(
        "--min-slice-samples",
        type=int,
        default=DEFAULT_MIN_SLICE_SAMPLES,
        help="Worst-slice gate: slices below this sample size are reported, not adjudicated",
    )
    parser.add_argument(
        "--calibration",
        default=None,
        help="LLM-as-judge calibration dataset JSON path (recorded verdicts vs human labels)",
    )
    parser.add_argument(
        "--calibration-baseline",
        default=None,
        help="Previous calibration payload/dataset JSON path for drift comparison",
    )
    parser.add_argument("--min-kappa", type=float, default=DEFAULT_MIN_KAPPA)
    parser.add_argument("--min-agreement", type=float, default=DEFAULT_MIN_AGREEMENT)
    parser.add_argument(
        "--min-calibration-samples", type=int, default=DEFAULT_MIN_CALIBRATION_SAMPLES
    )
    parser.add_argument(
        "--known-failures",
        default=None,
        help="Expected-fail registry JSON path (single-run mode): registered, unexpired failures stay visible without blocking; new or expired failures block",
    )
    parser.add_argument(
        "--today",
        default=None,
        help="ISO date (YYYY-MM-DD) for known-failure expiry checks (default: today)",
    )
    args = parser.parse_args(argv)
    if args.fixtures is None and args.calibration is None:
        parser.error("--fixtures is required unless --calibration is given")
    if args.calibration_baseline is not None and args.calibration is None:
        parser.error("--calibration-baseline requires --calibration")
    if args.known_failures is not None and args.fixtures is None:
        parser.error("--known-failures requires --fixtures")
    if args.today is not None and args.known_failures is None:
        parser.error("--today requires --known-failures")
    multi_mode = bool(args.extra_run_fixtures) or args.baseline_stats is not None
    if multi_mode and args.known_failures is not None:
        parser.error("--known-failures is single-run only; multi-run statistics gate on pass rates")
    calibration = None
    calibration_gate = None
    calibration_drift = None
    try:
        _validate_slice_thresholds(args.min_slice_pass_rate, args.min_slice_samples)
        if args.calibration is not None:
            calibration = compute_calibration(
                json.loads(Path(args.calibration).read_text(encoding="utf-8"))
            )
            calibration_gate = evaluate_calibration_gate(
                calibration,
                min_kappa=args.min_kappa,
                min_agreement=args.min_agreement,
                min_samples=args.min_calibration_samples,
            )
            if args.calibration_baseline is not None:
                calibration_drift = compare_calibration(
                    calibration,
                    load_calibration_baseline(
                        json.loads(
                            Path(args.calibration_baseline).read_text(encoding="utf-8")
                        )
                    ),
                )
        if args.fixtures is None:
            payload = {
                "calibration": calibration,
                "calibration_gate": calibration_gate,
                "calibration_drift": calibration_drift,
                "slices": None,
                "slice_gate": None,
            }
            if args.json_out:
                Path(args.json_out).write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
            markdown = render_calibration_markdown(
                calibration, calibration_gate, calibration_drift
            ) + "\n"
            if args.md_out:
                Path(args.md_out).write_text(markdown, encoding="utf-8")
            else:
                print(markdown)
            return 0 if calibration_gate["passed"] else 1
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
        _apply_budget_overrides(data, args)
        recorded_store = None
        if args.recorded:
            recorded_store = load_recorded_store(
                json.loads(Path(args.recorded).read_text(encoding="utf-8"))
            )
        if multi_mode:
            datasets = [data]
            for extra_path in args.extra_run_fixtures:
                extra = json.loads(Path(extra_path).read_text(encoding="utf-8"))
                if not isinstance(extra, dict):
                    raise FixtureError(f"extra run fixtures {extra_path!r} must be a JSON object")
                _apply_budget_overrides(extra, args)
                datasets.append(extra)
            baseline_stats = None
            baseline_path = args.baseline_stats or args.baseline
            if baseline_path:
                baseline_stats = load_baseline_stats(
                    json.loads(Path(baseline_path).read_text(encoding="utf-8"))
                )
            result = run_multi_evals(
                datasets,
                sample_size=args.sample_size,
                replay=args.replay,
                recorded_store=recorded_store,
                min_score=args.min_score,
                critical_lower=args.critical_lower,
                suite_lower=args.suite_lower,
                baseline_stats=baseline_stats,
                z=args.wilson_z,
                min_slice_pass_rate=args.min_slice_pass_rate,
                min_slice_samples=args.min_slice_samples,
            )
            payload = {
                "statistics": result["statistics"],
                "gate": result["gate"],
                "paired": result["paired"],
                "slices": result["statistics"]["slices"],
                "slice_gate": result["gate"]["slice_gate"],
                "runs": result["runs"],
                "calibration": calibration,
                "calibration_gate": calibration_gate,
                "calibration_drift": calibration_drift,
            }
            if args.json_out:
                Path(args.json_out).write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
            markdown = render_multi_markdown(
                result["statistics"], result["gate"], result["paired"]
            )
            if calibration is not None:
                markdown += "\n" + render_calibration_markdown(
                    calibration, calibration_gate, calibration_drift
                ) + "\n"
            if args.md_out:
                Path(args.md_out).write_text(markdown, encoding="utf-8")
            else:
                print(markdown)
            return 0 if result["gate"]["passed"] and (calibration_gate is None or calibration_gate["passed"]) else 1
        known_registry = None
        known_today = None
        if args.known_failures is not None:
            known_registry = load_known_fail_registry(
                json.loads(Path(args.known_failures).read_text(encoding="utf-8"))
            )
            if args.today is not None:
                known_today = _parse_iso_date(args.today, "--today")
        report = run_evals(
            data,
            sample_size=args.sample_size,
            replay=args.replay,
            recorded_store=recorded_store,
        )
    except (OSError, json.JSONDecodeError, FixtureError) as exc:
        print(f"eval harness: malformed input: {exc}", file=sys.stderr)
        return 2
    gate = evaluate_gate(
        report,
        min_score=args.min_score,
        min_slice_pass_rate=args.min_slice_pass_rate,
        min_slice_samples=args.min_slice_samples,
        known_failures=known_registry,
        today=known_today,
    )
    diff = None
    if args.baseline:
        try:
            baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
            if isinstance(baseline, dict) and isinstance(baseline.get("report"), dict):
                baseline = baseline["report"]
            diff = diff_reports(report, baseline)
        except (OSError, json.JSONDecodeError, KeyError, FixtureError) as exc:
            print(f"eval harness: malformed baseline: {exc}", file=sys.stderr)
            return 2
    payload = {
        "report": report,
        "gate": gate,
        "diff": diff,
        "slices": report["slices"],
        "slice_gate": gate["slice_gate"],
        "calibration": calibration,
        "calibration_gate": calibration_gate,
        "calibration_drift": calibration_drift,
        "known_failures": gate["known_failures"],
    }
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    markdown = render_markdown(report, gate, diff)
    if gate["known_failures"] is not None:
        markdown += "\n" + render_known_failures_markdown(gate["known_failures"])
    if calibration is not None:
        markdown += "\n" + render_calibration_markdown(
            calibration, calibration_gate, calibration_drift
        ) + "\n"
    if args.md_out:
        Path(args.md_out).write_text(markdown, encoding="utf-8")
    else:
        print(markdown)
    return 0 if gate["passed"] and (calibration_gate is None or calibration_gate["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
