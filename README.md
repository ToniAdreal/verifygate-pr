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

Honest boundary: the harness replays recorded fixtures and makes no
live model calls. Recording fixtures from a live endpoint is an
upstream step; the gate itself stays deterministic and replayable,
which is the same discipline the evidence chain applies to code.
Seeded sampling (`--sample-size` with the fixture `seed`) selects a
reproducible subset for large suites.

## Status

MVP. VerifyGate core: 2,921 tests passing, version 1.208.0. This
action is the GitHub-native distribution of the same engine. Pricing
experiments (hosted retention, team policies, audit exports) are
hypotheses, not live plans; the action and the viewer are free and
open source.

## License

MIT. See [LICENSE](LICENSE).
