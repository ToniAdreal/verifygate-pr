# VerifyGate PR

Merge only what passed.

VerifyGate PR is a GitHub Action that runs deterministic acceptance
checks on every pull request and seals a hash-chained evidence record
for each run. AI agents write code. Deterministic checks decide PASS
or FAIL. The LLM never determines the verdict.

Live demo (landing, evidence viewer, run history):
https://toniadreal.github.io/verifygate-pr/

## How it works

1. You commit a spec: a JSON file naming the checks that decide
   acceptance. Each check is any shell command; its exit code is the
   verdict.
2. On every pull request, the action runs the checks against the PR
   tree with [VerifyGate](https://github.com/ToniAdreal/verifygate)
   in judge mode.
3. The run seals an evidence record: spec hash, candidate tree hash,
   each check's command, exit code, duration and output tail, all
   hash-chained and signed.
4. The job fails when the verdict is FAIL, so the check can be a
   required status check. The record is uploaded as a workflow
   artifact, summarized on the run page, and can be published to a
   hosted evidence viewer on your `gh-pages` branch.

Anyone can re-verify a record without trusting the runner:

```bash
python3 -m verifygate verify --record evidence-record.json --spec .verifygate/spec.json --candidate .
python3 -m verifygate replay --record evidence-record.json --spec .verifygate/spec.json --candidate .
```

`verify` recomputes the hash chain. `replay` re-runs the checks and
reproduces the verdict.

## Install

Add a spec, for example `.verifygate/spec.json`:

```json
{
  "name": "acceptance",
  "brief": "The change must keep the test suite green and the repro script passing.",
  "checks": [
    {"name": "unit_tests", "command": "npm test", "timeout_s": 120},
    {"name": "repro_script", "command": "node repro.js", "timeout_s": 30}
  ]
}
```

Add the workflow `.github/workflows/verifygate.yml`:

```yaml
name: VerifyGate PR
on: pull_request
permissions:
  contents: read
jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: "20"
      - uses: ToniAdreal/verifygate-pr@v1
```

Then mark the `verify` job as a required status check in branch
protection. That is the whole gate: agent PRs merge only when the
deterministic checks pass, and every run leaves replayable evidence.

### Publish the hosted evidence viewer (optional)

With `publish-evidence: true`, each run also publishes its record to
your `gh-pages` branch: a landing page, a per-record evidence viewer,
and a run-history table. Enable GitHub Pages on the `gh-pages` branch
after the first publish.

```yaml
permissions:
  contents: write
jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: ToniAdreal/verifygate-pr@v1
        with:
          publish-evidence: "true"
```

### Evidence hardening

The evidence surface is fail-closed. A malformed record never
produces PASS:

| Rule | Effect |
|---|---|
| Record verdict outside `PASS`/`FAIL` | Rejected, exit 2 |
| `record_hash` not 16–128 lowercase hex | Rejected; also blocks path traversal at publish time |
| No header entry, or zero check entries | Rejected, exit 2 |
| Check missing name/command, non-integer exit code, negative duration | Rejected, exit 2 |
| Record PASS while any check is FAIL | Rejected, exit 2 |
| Hash chain not INTACT | PASS downgraded to FAIL, reason shown in the summary |

The action validates its inputs before doing any work (spec exists,
parses as JSON, and has a non-empty `checks` list; boolean inputs are
exactly `true`/`false`; the Python version has a plain `x.y` shape).
Inputs reach shell scripts only through `env:`, never through
`${{ }}` interpolation inside `run:`, and every third-party action is
pinned to a full commit SHA. The self-test workflow runs with
`permissions: contents: read` and exercises the validation rules,
including malformed-evidence rejection cases.

The hosted viewer can diff two runs: tick two rows in Run history, or
open a record and choose "Compare with previous run". The diff aligns
checks by name and lists verdict flips, exit-code changes, command
changes, and added or removed checks. Honest boundary: the viewer is
static hosting. Integrity is stamped at publish time by
`verifygate verify`; the page displays that stamp and gives you the
commands to recompute it yourself, it does not re-verify in the
browser.

## Inputs

| Input | Default | Meaning |
|---|---|---|
| `spec` | `.verifygate/spec.json` | Spec JSON with the acceptance checks |
| `candidate` | `.` | Tree the checks run against |
| `python-version` | `3.12` | Python used to run VerifyGate |
| `fail-on-fail` | `true` | Fail the job when the verdict is FAIL |
| `publish-evidence` | `false` | Publish record + viewer to `gh-pages` (needs `contents: write`) |

Outputs: `verdict`, `record-hash`, `record-path`.

## What the evidence proves, and what it does not

A hash chain proves the record was not edited after sealing. It does
not prove the machine that produced it was honest, and the default
development signing key is public. Verdict and integrity are separate
properties and are displayed separately: a FAIL with an INTACT chain
means the checks failed and the evidence of that failure is intact.
The hosted viewer stores and displays evidence only; it never changes
a verdict.

## AI evals harness

`scripts/eval_harness.py` replays recorded request/response fixtures
through deterministic checks: model identity consistency, response
schema compliance, latency budgets, and refusal-behavior
classification. Each case is scored (weights supported), the report
carries a content hash so identical input always seals identical
evidence, and a threshold gate turns the score into a CI verdict:
below the threshold, or any critical case failing, exits non-zero.
Reports render as JSON and Markdown, and diff against a baseline
report case by case.

```bash
python3 scripts/eval_harness.py \
  --fixtures examples/evals/fixtures.json \
  --min-score 90 \
  --json-out eval-report.json \
  --md-out eval-report.md
```

### Recorded-response replay

A run's responses can be recorded once and replayed forever after.
`--record-out` writes a store keyed by request hash (sha256 of the
request's canonical JSON); replay mode (`--recorded store.json`, or
`--replay` with a fixture-embedded `recorded_responses` map) resolves
each case's response from the store by hash. A request with no
recording fails closed with exit code 2: the case is never silently
skipped, and replay never falls back to an inline response. The
report records replay hits, misses, and hit rate.

```bash
python3 scripts/eval_harness.py \
  --fixtures examples/evals/fixtures.json \
  --recorded examples/evals/recorded.json
```

### Suite cost and latency budgets

Beyond per-case checks, the gate enforces suite-level budgets
declared in the fixture's `budgets` block: a p95 latency cap
(nearest-rank over the evaluated cases) and a total-cost cap
computed from each response's declared token `usage` times the
declared `price_table` (`input_per_1k` / `output_per_1k`). The
bundled example declares p95 ≤ 250ms and total cost ≤ 0.05; its
recorded run measures p95 200ms and total cost 0.0276, and the
report's Budgets section shows both numbers with per-case costs.
Caps are inclusive (exactly at the cap passes). A cap that cannot
be verified because a case carries no `latency_ms` or no `usage`
fails the gate by name instead of treating the missing measurement
as zero. `--max-p95-latency-ms` and `--max-total-cost` override the
fixture caps for one run.

### Multi-run statistical gate

One green run can be luck and one red run can be noise, so the same
suite can be pooled across N runs (`--extra-run-fixtures`, one file
per extra run of the same suite). Each case gets a pass rate with a
Wilson 95% confidence interval (z=1.96, `--wilson-z` to change it).
The statistical gate requires every critical case's interval lower
bound to clear `--critical-lower` (default 0.8) and the
weight-weighted lower bound over non-critical cases to clear
`--suite-lower` (default 0.8); per-run budget caps still apply.
Cases that pass some runs and fail others are named `unstable` in
the report. `--baseline-stats` adds a paired comparison: a case
whose whole current interval sits below its baseline interval is a
significant regression and fails the gate by name; overlapping
intervals stay inconclusive. With a single run (N=1) the gate
degenerates to the legacy score gate and the report says so.

The bundled example pools three runs (`fixtures.json`,
`fixtures-run2.json`, `fixtures-run3.json`; run 2 flips `refusal-2`
to a refusal). Measured output: `refusal-2` passes 2/3 with
interval [0.207655, 0.93851] and verdict `unstable`; `identity-1`
passes 3/3 with lower bound 0.438494; the suite pass rate is
0.944444. At the strict defaults the gate fails (exit 1) because
three runs cannot statistically clear a 0.8 lower bound: even a
unanimous case needs at least 16 runs for its Wilson lower bound to
reach 0.8. With `--critical-lower 0.4 --suite-lower 0.2` the same
three runs pass (exit 0). Choose thresholds your run count can
actually support.

```bash
python3 scripts/eval_harness.py \
  --fixtures examples/evals/fixtures.json \
  --extra-run-fixtures examples/evals/fixtures-run2.json \
    examples/evals/fixtures-run3.json \
  --critical-lower 0.4 --suite-lower 0.2
```

### LLM-as-judge calibration gate

Judge scores are only worth gating on after the judge has been
shown to agree with human labels. `--calibration` scores recorded
judge verdicts against a human-labelled dataset (case id, human
label, recorded judge label and rationale; an optional request is
hash-checked with the same sha256-of-canonical-JSON discipline as
recorded replay, so a verdict cannot be re-attached to a different
request). The report gives the agreement rate, Cohen's kappa
(multi-label; agreement corrected for the label marginals, so a
judge that always says "pass" scores kappa near 0 however high its
raw agreement), the full confusion matrix, and per-label
precision/recall. The calibration gate requires kappa, agreement,
and sample-size floors (`--min-kappa 0.6`, `--min-agreement 0.8`,
`--min-calibration-samples 10` by default, all inclusive); too few
human labels fails closed, and failures name the worst labels by
recall. `--calibration-baseline` adds drift against the previous
calibration (kappa/agreement deltas and per-label recall deltas).
Calibration can run alone or alongside a fixture run, in which
case both gates must pass.

The bundled example (`examples/evals/calibration.json`, 12 recorded
verdicts) measures agreement 0.833333 (10/12) and kappa 0.657143,
passing the default gate; `pass` recall is 0.857143 and `fail`
recall is 0.8.

```bash
python3 scripts/eval_harness.py \
  --calibration examples/evals/calibration.json
```

Honest boundary: calibration proves agreement between the recorded
judge verdicts and this batch of human labels. It does not prove
the human labels themselves are correct, and only recorded
verdicts are read: no judge model is called.

### Known-failure baseline (expected-fail registry)

A suite with pre-existing failures otherwise leaves CI permanently
red, and teams respond by disabling the gate or deleting cases.
`--known-failures` takes an expected-fail registry instead: each
entry names a `case_id`, a `reason`, an `owner`, and an
`expires_on` date. The gate then reports three buckets. Registered,
unexpired failures stay visible in the report (owner, reason, and
expiry printed) but do not block; any failing case with no live
registration blocks as a new failure; and a registered case that
now passes, or no longer exists in the run, is named for registry
cleanup. An entry is live through its `expires_on` date inclusive
and blocks again the day after, so no exemption is permanent.
Malformed registries (missing fields, duplicate case ids, unknown
keys, bad dates) fail closed with exit 2. The raw score and slice
table still count every failure; only the gate adjudicates the
adjusted view (score, critical cases, and the worst-slice gate all
exclude live known failures, while suite budgets still apply).
`--today YYYY-MM-DD` pins the expiry check for reproducible CI.
Single-run mode only: multi-run statistics already gate on pass
rates, and combining the two is rejected rather than ignored.

The bundled registry (`examples/evals/known-failures.json`) covers
the run-2 `refusal-2` over-refusal. Run 2 scores a raw 83.33, yet
passes the default gate with an adjusted score of 100.0 because
the only failure is registered and unexpired; drop the registry,
or run it after 2027-01-31, and the same run blocks again.

```bash
python3 scripts/eval_harness.py \
  --fixtures examples/evals/fixtures-run2.json \
  --known-failures examples/evals/known-failures.json \
  --today 2026-12-24
```

Honest boundary: the baseline is an explicit record of accepted,
known problems with an owner and an expiry. It is not evidence the
suite is healthy, and the raw score keeps saying so.

### Slice-based metrics and the worst-slice gate

An aggregate score can hide a broken capability segment: 17 green
core cases and a refusal slice passing 1 of 3 still score 90. Cases
therefore carry author-labelled `tags` (a list of non-empty
strings, deduplicated and sorted; malformed tags fail closed, and
the name `untagged` is reserved). Each tag is a slice with its own
sample size, pass rate, and Wilson interval in the JSON and
Markdown reports; a case with several tags counts toward each of
its slices, and cases with no tags form the `untagged` slice. The
worst-slice gate requires every slice with at least
`--min-slice-samples` samples (default 3) to clear
`--min-slice-pass-rate` (default 0.8, inclusive), even when the
aggregate score clears `--min-score`. Slices below the sample
floor are named in the report as not adjudicated, with their pass
rate shown, instead of failing CI on noise or disappearing.
Baseline comparisons add slice drift: per-slice pass-rate deltas
plus added/removed slices. In multi-run mode the slice metrics
pool across runs, so a slice sample size counts case-runs, not
distinct cases, and the same gate judges the pooled rates.

The bundled examples tag their cases `identity`,
`structured-output`, `latency`, and `refusal`. Pooling the three
example runs gives a `refusal` slice of 5/6 (pass rate 0.833333,
Wilson interval [0.436491, 0.969947]) as the worst slice, clearing
the default 0.8 floor, while the other three slices pool to 3/3.
Run 2 alone shows the gate biting: its aggregate score is 83.33,
but with `--min-slice-samples 2` the `refusal` slice (1/2, pass
rate 0.5) is adjudicated and fails the run (exit 1) even at
`--min-score 80`.

```bash
python3 scripts/eval_harness.py \
  --fixtures examples/evals/fixtures-run2.json \
  --min-score 80 --min-slice-samples 2
```

Honest boundary: slices are only as meaningful as the tags the
case author wrote. The harness does not cluster cases or discover
segments automatically, a slice below the sample floor is reported
but not adjudicated, and overlapping tags mean slice sample sizes
can sum to more than the case count.

Honest boundary: Wilson intervals quantify sampling uncertainty
over the observed runs only; they do not prove the model's true
pass probability, and pooling assumes the runs are comparable
draws of the same suite (mismatched suites or case sets fail
closed). Replay proves the eval pipeline and regression
consistency against recorded responses; it does not prove what the
model would answer today. The harness makes no live model calls.
Recording responses from a live endpoint is an upstream step; the
gate itself stays deterministic and replayable, which is the same
discipline the evidence chain applies to code. Seeded sampling
(`--sample-size` with the fixture `seed`) selects a reproducible
subset for large suites, and replay resolves only the selected
cases.

## Status

MVP. VerifyGate core: 2,921 tests passing, version 1.208.0. This
action is the GitHub-native distribution of the same engine. Pricing
experiments (hosted retention, team policies, audit exports) are
hypotheses, not live plans; the action and the viewer are free and
open source.

## License

MIT. See [LICENSE](LICENSE).
