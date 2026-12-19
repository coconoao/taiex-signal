#!/usr/bin/env python3
"""L1+L4 本地 records 與研究分支同步（Claude 子代理寫，Muse 驗證，2026-12-19）。

背景：部署未批，GitHub Actions schedule 只認 main 上的 workflow，
故 2026-12-21 起先由本地 Muse cron 跑 poller/計分，records 落本地
~/workspace/taiex-signal/l1l4/，再用本腳本同步到研究分支
feat/chips-shrinkage-direct-ridge（append-only 檔案整檔複製，內容只增不改；
複製前驗證遠端既有列為本地前綴，否則中止不覆寫）。

子命令：
  pull-shadow   git fetch 後把研究分支 shadow/records/shadow_daily.jsonl
                寫到本地 l1l4（poller 讀當日 formal pred 用）
  push-records  worktree 切研究分支，複製本地 records 進 repo，
                有 diff 才 commit + push（不 merge main、不部署）
  --dry-run     只印將做什麼，不寫檔不 commit

同步檔案（本地 -> repo）：
  l1l4/shadow/records/intraday_invalidation_shadow.jsonl -> shadow/records/
  analyst/records/analyst_daily.jsonl                     -> analyst/records/
  analyst/records/analyst_scoring_ledger.jsonl            -> analyst/records/
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

BRANCH = "feat/chips-shrinkage-direct-ridge"
HOME = Path.home()
REPO = HOME / "workspace/taiex-signal/repo"
LOCAL = HOME / "workspace/taiex-signal"
FILES = [
    ("l1l4/shadow/records/intraday_invalidation_shadow.jsonl",
     "shadow/records/intraday_invalidation_shadow.jsonl"),
    ("analyst/records/analyst_daily.jsonl", "analyst/records/analyst_daily.jsonl"),
    ("analyst/records/analyst_scoring_ledger.jsonl",
     "analyst/records/analyst_scoring_ledger.jsonl"),
]


def run(cmd, cwd=None, check=True):
    out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed: {out.stderr.strip()[:500]}")
    return out


def append_only_ok(old: str, new: str) -> bool:
    """舊內容必須是新內容前綴（逐列），防止覆寫/回填改寫。"""
    old_lines = [l for l in old.splitlines() if l.strip()]
    new_lines = [l for l in new.splitlines() if l.strip()]
    return new_lines[:len(old_lines)] == old_lines


def pull_shadow(dry_run=False, repo=REPO, local=LOCAL):
    run(["git", "fetch", "origin", BRANCH], cwd=repo)
    content = run(["git", "show", f"origin/{BRANCH}:shadow/records/shadow_daily.jsonl"],
                  cwd=repo).stdout
    dest = local / "l1l4/shadow/records/shadow_daily.jsonl"
    last = [json.loads(l) for l in content.splitlines() if l.strip()][-1]
    result = {"action": "pull-shadow", "dest": str(dest),
              "last_origin": last.get("forecast_origin"), "dry_run": dry_run}
    if not dry_run:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    return result


def push_records(dry_run=False, repo=REPO, local=LOCAL):
    run(["git", "fetch", "origin", BRANCH], cwd=repo)
    with tempfile.TemporaryDirectory() as td:
        wt = Path(td) / "wt"
        run(["git", "worktree", "add", "--detach", str(wt), f"origin/{BRANCH}"], cwd=repo)
        try:
            changed = []
            for src_rel, dst_rel in FILES:
                src, dst = local / src_rel, wt / dst_rel
                if not src.exists():
                    continue
                new = src.read_text(encoding="utf-8")
                old = dst.read_text(encoding="utf-8") if dst.exists() else ""
                if new == old:
                    continue
                if not append_only_ok(old, new):
                    raise RuntimeError(f"{dst_rel} 非 append-only（遠端列不是本地前綴），中止不覆寫")
                changed.append(dst_rel)
                if not dry_run:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(new, encoding="utf-8")
            result = {"action": "push-records", "changed": changed, "dry_run": dry_run}
            if changed and not dry_run:
                run(["git", "add", *changed], cwd=wt)
                run(["git", "-c", "user.name=Muse", "-c",
                     "user.email=cosassist@muse.ai", "commit", "-m",
                     "data(l1l4): sync intraday shadow + analyst scoring records (append-only)"],
                    cwd=wt)
                run(["git", "push", "origin", f"HEAD:{BRANCH}"], cwd=wt)
                result["commit"] = run(["git", "rev-parse", "HEAD"], cwd=wt).stdout.strip()
            return result
        finally:
            run(["git", "worktree", "remove", "--force", str(wt)], cwd=repo, check=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="L1+L4 records 同步")
    ap.add_argument("command", choices=["pull-shadow", "push-records"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    fn = pull_shadow if a.command == "pull-shadow" else push_records
    print(json.dumps(fn(dry_run=a.dry_run), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
