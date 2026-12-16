// VerifyGate PR evidence viewer. Renders sealed evidence records.
// The viewer stores and displays evidence only; it never changes a verdict.

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function verdictPill(v) {
  const cls = v === "PASS" ? "pass" : v === "FAIL" ? "fail" : "neutral";
  return `<span class="pill ${cls}">${esc(v)}</span>`;
}

function chainLabel(integrity) {
  if (integrity === "INTACT") return `<span class="linkicon">⛓</span> <span class="ok">INTACT</span>`;
  if (integrity === "INVALID") return `<span class="linkicon">⛓</span> <span class="bad">INVALID</span>`;
  return `<span class="linkicon">⛓</span> <span>${esc(integrity || "UNVERIFIED")}</span>`;
}

async function loadIndex() {
  const res = await fetch("data/index.json");
  if (!res.ok) throw new Error("index load failed");
  return res.json();
}

async function loadRecord(hash) {
  const res = await fetch(`data/records/${hash}.json`);
  if (!res.ok) throw new Error("record load failed");
  return res.json();
}

function headerOf(record) {
  return (record.entries || []).find((e) => e.kind === "header") || {};
}

function checksOf(record) {
  return (record.entries || []).filter((e) => e.kind === "check");
}

function shortHash(h) {
  return h ? h.slice(0, 12) : "";
}

async function renderEvidence() {
  const root = document.getElementById("evidence-root");
  const params = new URLSearchParams(location.search);
  let hash = params.get("r");
  try {
    const index = await loadIndex();
    if (!hash && index.records.length) hash = index.records[0].record_hash;
    const meta = index.records.find((r) => r.record_hash === hash) || {};
    const record = await loadRecord(hash);
    const header = headerOf(record);
    const checks = checksOf(record);
    const verdict = record.verdict || "FAIL";
    const integrity = meta.integrity || "UNVERIFIED";

    const checkRows = checks.map((c) => `
      <tr>
        <td>${esc(c.name)}</td>
        <td class="mono">${esc(c.command)}</td>
        <td>${esc(c.exit_code)}</td>
        <td>${((c.duration_ms || 0) / 1000).toFixed(1)}s</td>
        <td>${verdictPill(c.verdict)}</td>
      </tr>`).join("");

    const tails = checks.filter((c) => c.stdout_tail || c.stderr_tail).map((c) => `
      <h3 style="margin:18px 0 8px">${esc(c.name)} output</h3>
      <pre class="tail mono">${esc((c.stdout_tail || "") + (c.stderr_tail || ""))}</pre>`).join("");

    const entryHashes = (record.entries || []).map((e) =>
      `<span class="hashnode mono" title="${esc(e.kind)}">${esc(shortHash(e.hash))}</span>`).join('<span class="linkicon">→</span>');

    root.innerHTML = `
      <p class="meta">${esc(meta.repo || "VerifyGate sample run")}${meta.pr ? ` · PR #${esc(meta.pr)}` : ""}${meta.commit ? ` · <span class="mono">${esc(meta.commit)}</span>` : ""}</p>
      <div class="card" style="margin:16px 0">
        <div class="verdict-banner">
          <span class="big-verdict ${verdict === "PASS" ? "pass" : "fail"}">${esc(verdict)}</span>
          <span class="chain">Hash chain: ${chainLabel(integrity)}</span>
        </div>
        <dl class="kv" style="margin-top:18px">
          <dt>Spec</dt><dd class="mono">${esc(header.spec_name || "")}</dd>
          <dt>Record</dt><dd class="mono">${esc(record.record_hash || "")}</dd>
          <dt>Created</dt><dd>${esc(record.created_at || "")}</dd>
          <dt>Mode</dt><dd>${esc(header.mode || "")}</dd>
          <dt>VerifyGate</dt><dd>${esc(record.version || "")}</dd>
        </dl>
      </div>
      <div class="card">
        <h2 style="font-size:20px;margin-bottom:12px">Checks</h2>
        <table>
          <thead><tr><th>Check</th><th>Command</th><th>Exit</th><th>Duration</th><th>Verdict</th></tr></thead>
          <tbody>${checkRows}</tbody>
        </table>
        ${tails}
      </div>
      <div class="card" style="margin-top:20px">
        <h2 style="font-size:20px;margin-bottom:12px">Hash chain</h2>
        <div class="hashlist">${entryHashes}<span class="linkicon">→</span><span class="hashnode mono">${esc(shortHash(record.record_hash))}</span></div>
        <p class="meta" style="margin-top:14px">Integrity state was stamped at publish time by <span class="mono">verifygate verify</span>. Recompute it yourself:</p>
        <pre class="tail mono">python3 -m verifygate verify --record ${esc(shortHash(record.record_hash))}.json --spec &lt;spec&gt; --candidate &lt;dir&gt;
python3 -m verifygate replay --record ${esc(shortHash(record.record_hash))}.json --spec &lt;spec&gt; --candidate &lt;dir&gt;</pre>
        <p style="margin-top:14px"><a class="btn secondary small" href="data/records/${esc(record.record_hash)}.json">Download record JSON</a>
        <a class="btn secondary small" href="history.html">Run history</a></p>
      </div>`;
  } catch (err) {
    root.innerHTML = `<div class="card"><p>Could not load this evidence record. ${esc(err.message)}</p></div>`;
  }
}

async function renderHistory() {
  const root = document.getElementById("history-root");
  try {
    const index = await loadIndex();
    const rows = index.records.map((r) => `
      <tr>
        <td>${esc((r.created_at || "").replace("T", " ").slice(0, 16))}</td>
        <td>${r.pr ? `#${esc(r.pr)}` : "—"}</td>
        <td class="mono">${esc(r.commit || shortHash(r.record_hash))}</td>
        <td>${verdictPill(r.verdict)}</td>
        <td>${esc(r.checks ?? "")}</td>
        <td><span class="chain">${chainLabel(r.integrity)}</span></td>
        <td><a class="btn secondary small" href="evidence.html?r=${esc(r.record_hash)}">Replay</a></td>
      </tr>`).join("");
    root.innerHTML = `
      <div class="card">
        <table>
          <thead><tr><th>Run time</th><th>PR</th><th>Commit</th><th>Verdict</th><th>Checks</th><th>Hash chain</th><th>Action</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <p class="meta" style="margin-top:12px">Selecting a run opens its sealed evidence record. Replay re-runs the deterministic checks against the recorded candidate and spec.</p>`;
  } catch (err) {
    root.innerHTML = `<div class="card"><p>Could not load run history. ${esc(err.message)}</p></div>`;
  }
}

async function renderLandingPreview() {
  const root = document.getElementById("preview-root");
  if (!root) return;
  try {
    const index = await loadIndex();
    const first = index.records.find((r) => r.verdict === "PASS") || index.records[0];
    if (!first) return;
    const record = await loadRecord(first.record_hash);
    const checks = checksOf(record);
    const rows = checks.map((c) => `
      <tr><td>${esc(c.name)}</td><td class="mono">${esc(c.command)}</td><td>${esc(c.exit_code)}</td>
      <td>${((c.duration_ms || 0) / 1000).toFixed(1)}s</td><td>${verdictPill(c.verdict)}</td></tr>`).join("");
    root.innerHTML = `
      <div class="verdict-banner">
        <span class="big-verdict ${first.verdict === "PASS" ? "pass" : "fail"}">${esc(first.verdict)}</span>
        <span class="chain">Hash chain: ${chainLabel(first.integrity)}</span>
      </div>
      <table style="margin-top:16px">
        <thead><tr><th>Check</th><th>Command</th><th>Exit</th><th>Duration</th><th>Verdict</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <p style="margin-top:16px"><a class="btn secondary small" href="evidence.html?r=${esc(first.record_hash)}">Open this evidence record</a></p>`;
  } catch (err) {
    root.innerHTML = `<p class="meta">Sample evidence is loading from the run history.</p>`;
  }
}
