"""Publish a VerifyGate evidence record to the gh-pages branch.

Copies the static viewer (landing, evidence viewer, run history) to the
gh-pages root if not present, stores the record JSON under
data/records/, and prepends an entry to data/index.json. The viewer
renders records client-side; integrity is stamped here from the
`verifygate verify` output captured during the run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile


def run(cmd: list[str], cwd: str) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True)
    ap.add_argument("--verify-output", required=True)
    ap.add_argument("--viewer-dir", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pr", default="")
    ap.add_argument("--commit", default="")
    args = ap.parse_args()

    with open(args.record, encoding="utf-8") as fh:
        record = json.load(fh)
    with open(args.verify_output, encoding="utf-8", errors="replace") as fh:
        verify_text = fh.read()

    integrity = "INTACT" if "RECORD INTACT" in verify_text else "UNVERIFIED"
    record_hash = record.get("record_hash", "")
    header = next((e for e in record.get("entries", []) if e.get("kind") == "header"), {})
    checks = [e for e in record.get("entries", []) if e.get("kind") == "check"]

    entry = {
        "record_hash": record_hash,
        "created_at": record.get("created_at", ""),
        "verdict": record.get("verdict", "FAIL"),
        "integrity": integrity,
        "spec_name": header.get("spec_name", ""),
        "checks": len(checks),
        "repo": args.repo,
        "pr": args.pr,
        "commit": args.commit[:7],
        "source": "GitHub Actions run",
    }

    token = os.environ.get("GITHUB_TOKEN", "")
    remote = f"https://x-access-token:{token}@github.com/{args.repo}.git"

    with tempfile.TemporaryDirectory() as tmp:
        run(["git", "clone", "--quiet", "--depth", "1", "--branch", "gh-pages", remote, tmp + "/pages"], cwd=tmp) \
            if _branch_exists(remote, tmp) else _init_orphan(remote, tmp)
        pages = tmp + "/pages"

        # Viewer assets: copy pages and assets if missing so local
        # customizations survive. Never copy the bundled data/ directory:
        # it would clobber the live evidence index on gh-pages.
        for name in os.listdir(args.viewer_dir):
            if name == "data":
                continue
            src = os.path.join(args.viewer_dir, name)
            dst = os.path.join(pages, name)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            elif not os.path.exists(dst):
                shutil.copy2(src, dst)

        records_dir = os.path.join(pages, "data", "records")
        os.makedirs(records_dir, exist_ok=True)
        with open(os.path.join(records_dir, f"{record_hash}.json"), "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=1)

        index_path = os.path.join(pages, "data", "index.json")
        index = {"records": []}
        if os.path.exists(index_path):
            with open(index_path, encoding="utf-8") as fh:
                index = json.load(fh)
        index["records"] = [r for r in index.get("records", []) if r.get("record_hash") != record_hash]
        index["records"].insert(0, entry)
        with open(index_path, "w", encoding="utf-8") as fh:
            json.dump(index, fh, indent=1)

        run(["git", "config", "user.name", "github-actions[bot]"], cwd=pages)
        run(["git", "config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com"], cwd=pages)
        run(["git", "add", "-A"], cwd=pages)
        run(["git", "commit", "--quiet", "-m", f"VerifyGate evidence {record_hash[:12]} ({entry['verdict']})"], cwd=pages)
        run(["git", "push", "--quiet", "origin", "gh-pages"], cwd=pages)

    print(f"published evidence {record_hash} verdict={entry['verdict']} integrity={integrity}")
    return 0


def _branch_exists(remote: str, tmp: str) -> bool:
    res = subprocess.run(
        ["git", "ls-remote", "--exit-code", "--heads", remote, "gh-pages"],
        cwd=tmp, capture_output=True,
    )
    return res.returncode == 0


def _init_orphan(remote: str, tmp: str) -> None:
    pages = tmp + "/pages"
    os.makedirs(pages)
    run(["git", "init", "--quiet"], cwd=pages)
    run(["git", "checkout", "--quiet", "--orphan", "gh-pages"], cwd=pages)
    run(["git", "remote", "add", "origin", remote], cwd=pages)


if __name__ == "__main__":
    raise SystemExit(main())
