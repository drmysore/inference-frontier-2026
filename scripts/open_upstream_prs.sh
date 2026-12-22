#!/usr/bin/env bash
# Publish all 39 verified drmysore/* branches as upstream Pull Requests via personal `gh` CLI.
# Usage:
#   ./scripts/open_upstream_prs.sh --dry-run
#   ./scripts/open_upstream_prs.sh
#   ./scripts/open_upstream_prs.sh --draft
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${SCRIPT_DIR}/../docs/upstream_prs.json"

DRY_RUN=0
DRAFT_FLAG=""
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --draft) DRAFT_FLAG="--draft" ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

python3 - "$MANIFEST" "$DRY_RUN" "$DRAFT_FLAG" <<'PYEOF'
import json, subprocess, sys

manifest_path, dry_run_s, draft_flag = sys.argv[1], sys.argv[2], sys.argv[3]
dry_run = dry_run_s == "1"
prs = json.loads(open(manifest_path, encoding="utf-8").read())

created, skipped, failed = 0, 0, 0
for idx, p in enumerate(prs, 1):
    up = p["upstream"]
    base = p["base"]
    head = f"drmysore:{p['branch']}"
    title = p["title"]
    body = p["body"]

    if not dry_run:
        chk = subprocess.run(
            ["gh", "pr", "list", "-R", up, "--head", head, "--state", "all", "--json", "url"],
            capture_output=True, text=True,
        )
        if chk.returncode == 0 and chk.stdout.strip() not in ("", "[]"):
            existing = json.loads(chk.stdout)[0]["url"]
            print(f"[{idx:02d}/{len(prs)}] SKIP (exists): {up} <- {head} -> {existing}")
            skipped += 1
            continue

    cmd = ["gh", "pr", "create", "-R", up, "--base", base, "--head", head, "--title", title, "--body", body]
    if draft_flag:
        cmd.append(draft_flag)

    if dry_run:
        print(f"[{idx:02d}/{len(prs)}] DRY-RUN: gh pr create -R {up} --base {base} --head {head} {draft_flag} --title {title!r}")
        continue

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        print(f"[{idx:02d}/{len(prs)}] CREATED: {res.stdout.strip()}")
        created += 1
    else:
        print(f"[{idx:02d}/{len(prs)}] FAILED ({up} {head}): {res.stderr.strip()}", file=sys.stderr)
        failed += 1

print(f"Done. total={len(prs)} created={created} skipped={skipped} failed={failed}")
PYEOF
