// Viewer diff tests: exercise the pure helpers exported by
// docs/assets/app.js under Node's built-in test runner.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { esc, diffChecks, diffIsEmpty } = require("../docs/assets/app.js");

const check = (name, verdict, exit_code, command) => ({
  kind: "check", name, verdict, exit_code, command, duration_ms: 10,
});

test("added check is reported", () => {
  const diff = diffChecks(
    [check("unit", "PASS", 0, "make test")],
    [check("unit", "PASS", 0, "make test"), check("lint", "PASS", 0, "make lint")],
  );
  assert.deepEqual(diff.added, ["lint"]);
  assert.deepEqual(diff.removed, []);
});

test("removed check is reported", () => {
  const diff = diffChecks(
    [check("unit", "PASS", 0, "make test"), check("lint", "PASS", 0, "make lint")],
    [check("unit", "PASS", 0, "make test")],
  );
  assert.deepEqual(diff.removed, ["lint"]);
  assert.deepEqual(diff.added, []);
});

test("verdict flip is reported with direction", () => {
  const diff = diffChecks(
    [check("unit", "FAIL", 1, "make test")],
    [check("unit", "PASS", 0, "make test")],
  );
  assert.deepEqual(diff.flipped, [{ name: "unit", from: "FAIL", to: "PASS" }]);
  assert.deepEqual(diff.exitChanges, [{ name: "unit", from: 1, to: 0 }]);
});

test("command change is reported", () => {
  const diff = diffChecks(
    [check("unit", "PASS", 0, "make test")],
    [check("unit", "PASS", 0, "npm test")],
  );
  assert.deepEqual(diff.commandChanges, [{ name: "unit", from: "make test", to: "npm test" }]);
  assert.deepEqual(diff.flipped, []);
});

test("identical runs produce an empty diff", () => {
  const run = [check("unit", "PASS", 0, "make test"), check("lint", "FAIL", 2, "make lint")];
  const diff = diffChecks(run, run.map((c) => ({ ...c })));
  assert.equal(diffIsEmpty(diff), true);
});

test("empty inputs produce an empty diff", () => {
  assert.equal(diffIsEmpty(diffChecks([], [])), true);
  assert.equal(diffIsEmpty(diffChecks(null, undefined)), true);
});

test("duplicate names align on first occurrence", () => {
  const diff = diffChecks(
    [check("unit", "PASS", 0, "a"), check("unit", "FAIL", 1, "b")],
    [check("unit", "PASS", 0, "a")],
  );
  assert.equal(diffIsEmpty(diff), true);
});

test("esc neutralizes markup in rendered fields", () => {
  assert.equal(esc(`<script>alert("x")</script>`), "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;");
  assert.equal(esc("a & b"), "a &amp; b");
  assert.equal(esc(null), "");
});
