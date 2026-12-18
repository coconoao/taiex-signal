#!/usr/bin/env python3
"""每日增量更新編排器：廣度 / 基差·OI / 融資 / 夜盤。

設計（2026-12-12，見 ../data-incremental-schedule.md）：
- postmarket（22:07 CST，+23:37 重試）：TWSE 廣度、TAIFEX 基差/OI/法人、
  TWSE MI_MARGN 融資（官方逐日，取代靜態 margin.csv 依賴）。
- night（06:17 CST，+07:07 重試）：TX 夜盤特徵。夜盤 15:00–翌日 05:00，
  TAIFEX 以 origin 日 D 戳記，盤後抓不到完整夜盤，必須盤前抓。
- 增量靠各腳本 raw 快取（data-backup/raw/、tx_night_cache/）+ 當月/當年
  強制重抓；全表由快取重建，歷史列不因增量被截斷。
- 存證：每列 feature_available_at_cst（既有欄）+ 本編排器寫
  incremental_status.json 與 append-only incremental_log.jsonl
  （run 時間、每表 before/after 列數與最大日期、新增日期、失敗清單）。
  廣度另有逐列 fetched_at；融資 margin_daily.csv 逐列 fetched_at。
- 不假造：缺日/缺值保持缺失（夜盤沿用 0 + has_night_session=0 慣例），
  禁止 ffill 冒充新資料；失敗明示於 status 並以非零 exit code 告警。
- 不寫正式 Supabase、不改正式模型。429 立即停（廣度腳本內建），靠快取續跑。

用法：
  python3 incremental_update.py --mode postmarket|night|all [--root DIR]
root 預設為 data-backup 的上層（tx_night_features.csv 與
fetch_taifex_night_gemini.py 所在處）。
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests

CST = dt.timezone(dt.timedelta(hours=8))
HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}


def now_cst() -> dt.datetime:
    return dt.datetime.now(CST)


def snapshot(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {"exists": False, "rows": 0, "max_date": None}
    df = pd.read_csv(csv_path, usecols=["date"])
    return {"exists": True, "rows": int(len(df)),
            "max_date": str(df["date"].max()) if len(df) else None,
            "dup_dates": int(df["date"].duplicated().sum())}


def run_step(name: str, cmd: list[str], cwd: Path, failures: list) -> bool:
    print(f"\n=== {name}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, text=True)
    print(f"=== {name} exit={p.returncode} {time.time()-t0:.1f}s", flush=True)
    if p.returncode != 0:
        failures.append(f"{name}: exit {p.returncode}")
        return False
    return True


# ---------------------------------------------------------------- 融資增量
def update_margin(root: Path, today: dt.date, failures: list, warnings: list) -> dict:
    """TWSE MI_MARGN 逐日官方融資/融券餘額，增量補齊 margin_daily.csv。

    種子：既有 e1_run/data/margin.csv（FinMind 彙整）優先，否則由
    taifex_basis_oi.csv 的 margin 欄回填；之後只用官方端點增量。
    非交易日 stat != OK -> 記錄為 no_data，不假造、不 ffill。
    """
    out = HERE / "margin_daily.csv"
    raw_dir = HERE / "raw" / "twse_margin"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cols = ["date", "margin_bal", "margin_units", "short_units",
            "feature_available_at_cst", "fetched_at", "source_url"]
    if out.exists():
        df = pd.read_csv(out, dtype={"date": str})
    else:
        seed = root / "e1_run" / "data" / "margin.csv"
        if seed.exists():
            df = pd.read_csv(seed, dtype={"date": str})
            src = f"seed:{seed}"
        else:
            b = pd.read_csv(HERE / "taifex_basis_oi.csv", dtype={"date": str})
            df = b[["date", "margin_bal", "margin_units", "short_units"]].dropna()
            src = "seed:taifex_basis_oi.csv margin cols"
        for c in cols:
            if c not in df:
                df[c] = None
        df = df[cols]
        print(f"margin seed from {src}: {len(df)} rows ..{df.date.max()}")
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    last = dt.date.fromisoformat(df.date.max())
    new_rows, no_data = [], []
    d = last + dt.timedelta(days=1)
    while d <= today:
        if d.weekday() < 5:  # 週末不查；假日由 stat 判定
            cache = raw_dir / f"mi_margn_{d:%Y%m%d}.json"
            url = ("https://www.twse.com.tw/exchangeReport/MI_MARGN"
                   f"?response=json&date={d:%Y%m%d}&selectType=MS")
            try:
                if cache.exists():
                    j = json.loads(cache.read_text(encoding="utf-8"))
                    fetched = dt.datetime.fromtimestamp(
                        cache.stat().st_mtime, CST).isoformat(timespec="seconds")
                else:
                    r = requests.get(url, headers=UA, timeout=30)
                    if r.status_code == 429:
                        failures.append(f"margin {d}: HTTP 429, stopping")
                        break
                    r.raise_for_status()
                    j = r.json()
                    cache.write_text(r.text, encoding="utf-8")
                    fetched = now_cst().isoformat(timespec="seconds")
                    time.sleep(0.35)
            except Exception as e:  # noqa: BLE001
                failures.append(f"margin {d}: {type(e).__name__} {e}")
                d += dt.timedelta(days=1)
                continue
            rows = {}
            for t in j.get("tables", []):
                for row in t.get("data", []):
                    rows[str(row[0])] = row
            if j.get("stat") != "OK" or "融資金額(仟元)" not in rows:
                no_data.append(str(d))  # 假日或尚未公布：明示，不回填
            else:
                def num(label):  # 今日餘額欄
                    return float(str(rows[label][-1]).replace(",", ""))
                new_rows.append({
                    "date": str(d),
                    "margin_bal": num("融資金額(仟元)") * 1000,
                    "margin_units": num("融資(交易單位)"),
                    "short_units": num("融券(交易單位)"),
                    # 保守可用時點：與基差表整列 21:30 CST 一致
                    "feature_available_at_cst": f"{d} 21:30:00",
                    "fetched_at": fetched, "source_url": url})
        d += dt.timedelta(days=1)
    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        df = df.drop_duplicates("date", keep="last").sort_values("date")
    df.to_csv(out, index=False)
    if no_data:
        warnings.append(f"margin no_data (holiday/not yet published): {no_data}")
    return {"rows": int(len(df)), "max_date": str(df.date.max()),
            "new_dates": [r["date"] for r in new_rows], "no_data": no_data}


# ---------------------------------------------------------------- 夜盤增量
def update_night(root: Path, today: dt.date, failures: list, warnings: list) -> dict:
    """抓當月+前月 TX 原始檔重算近 14 日夜盤特徵，合併回 tx_night_features.csv。

    沿用 fetch_taifex_night_gemini.build_features（口徑不變）；下載用 requests
    （urllib 對 TAIFEX 月檔會 IncompleteRead，見 fetch_tx_night_history.py）。
    當月 raw 每次重抓覆寫快取（舊 driver 快取檔名含迄日、永不刷新，是 bug）。
    只合併近 14 日窗口，歷史列不動；窗口外不因重算漂移。
    """
    sys.path.insert(0, str(root))
    import fetch_taifex_night_gemini as g  # noqa: E402

    cache_dir = root / "tx_night_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cur = today.replace(day=1)
    prev = (cur - dt.timedelta(days=1)).replace(day=1)
    frames = []
    for ms in (prev, cur):
        me = (ms.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
        # 迄日不超過今日；TAIFEX 對未來迄日回 alert 頁，逐日往前縮
        q_end = min(me, today)
        text = None
        for attempt in range(4):
            payload = dict(g.TAIFEX_DEFAULT_FORM)
            payload["queryStartDate"] = ms.strftime("%Y/%m/%d")
            payload["queryEndDate"] = q_end.strftime("%Y/%m/%d")
            try:
                r = requests.post(g.TAIFEX_DOWNLOAD_URL, data=payload,
                                  headers={"User-Agent": g.USER_AGENT}, timeout=60)
                if r.status_code == 429:
                    failures.append(f"night {ms:%Y-%m}: HTTP 429, stopping")
                    return {"rows": None, "max_date": None, "new_dates": []}
                r.raise_for_status()
                t = g.decode_taifex_bytes(r.content)
                if "交易日期" not in t:
                    raise ValueError(f"no CSV header, {len(r.content)} bytes")
                (cache_dir / f"tx_{ms:%Y%m%d}_{me:%Y%m%d}.csv").write_bytes(r.content)
                text = t
                time.sleep(1.0)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[night retry] {ms}~{q_end} {attempt+1}: {e}", flush=True)
                q_end -= dt.timedelta(days=1)
                time.sleep(2.0 * (attempt + 1))
        if text is None:
            failures.append(f"night {ms:%Y-%m}: fetch failed, cache kept as-is")
            cache = cache_dir / f"tx_{ms:%Y%m%d}_{me:%Y%m%d}.csv"
            if cache.exists():
                text = g.decode_taifex_bytes(cache.read_bytes())
                warnings.append(f"night {ms:%Y-%m}: using stale cache")
            else:
                continue
        parsed = g.parse_taifex_csv_text(text)
        if not parsed.empty:
            frames.append(parsed)
    if not frames:
        failures.append("night: no raw frames")
        return {"rows": None, "max_date": None, "new_dates": []}
    raw = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["date", "contract", "contract_month", "session"], keep="last")
    # 盤前 origin 日 D 的一般盤列尚不存在，build_features 預設以一般盤日期
    # 為日曆會把 D 的夜盤列整列丟掉（2026-12-14 實證：raw 有 12-14 夜盤、
    # 無 12-14 一般盤，夜盤列缺席）。把「晚於最後一般盤日、且不晚於今日」
    # 的夜盤日期併入日曆，只補 pending origin，歷史口徑不變。
    reg_dates = sorted(raw.loc[raw["session"] == "regular", "date"].unique())
    night_dates = sorted(raw.loc[raw["session"] == "night", "date"].unique())
    cal = list(reg_dates)
    if reg_dates:
        cal += [d for d in night_dates
                if reg_dates[-1] < d <= pd.Timestamp(today)]
    feats = g.build_features(raw, calendar_dates=pd.DatetimeIndex(cal))
    out = root / "tx_night_features.csv"
    old = pd.read_csv(out, dtype={"date": str}).set_index("date")
    before_max = old.index.max()
    merge_from = (today - dt.timedelta(days=14)).isoformat()
    window = feats[feats.index >= merge_from].copy()
    window.index = window.index.strftime("%Y-%m-%d")
    window.index.name = "date"
    # contract_month 型別對齊既有檔（float 形式 202612.0 / 空值）
    window["contract_month"] = pd.to_numeric(window["contract_month"], errors="coerce")
    merged = pd.concat([old[old.index < merge_from], window])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged.to_csv(out, index=True)
    new_dates = [d for d in merged.index if d > before_max]
    today_row = merged.loc[str(today)] if str(today) in merged.index else None
    if today.weekday() < 5 and (today_row is None or int(today_row.has_night_session) == 0):
        warnings.append(f"night: origin {today} has_night_session=0/missing "
                        "(holiday eve or TAIFEX not yet published; not fabricated)")
    return {"rows": int(len(merged)), "max_date": str(merged.index.max()),
            "new_dates": new_dates,
            "today_has_night": (int(today_row.has_night_session)
                                if today_row is not None else None)}


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["postmarket", "night", "all"], required=True)
    ap.add_argument("--root", default=str(HERE.parent),
                    help="tx_night_features.csv 所在目錄（預設 data-backup 上層）")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    today = now_cst().date()
    started = now_cst()
    failures: list[str] = []
    warnings: list[str] = []
    datasets: dict[str, dict] = {}

    if args.mode in ("postmarket", "all"):
        for name, csv in [("twse_breadth", HERE / "twse_breadth.csv"),
                          ("taifex_basis_oi", HERE / "taifex_basis_oi.csv")]:
            datasets[name] = {"before": snapshot(csv)}
        datasets["margin_daily"] = {"before": snapshot(HERE / "margin_daily.csv")}
        datasets["margin_daily"]["after"] = update_margin(root, today, failures, warnings)
        run_step("breadth", [sys.executable, "fetch_twse_breadth.py",
                             "--start", "2018-01-01", "--end", str(today),
                             "--refresh-recent-days", "3"], HERE, failures)
        run_step("basis_oi", [sys.executable, "fetch_taifex_basis_oi.py",
                              "--start", "2017-01-01", "--end", str(today),
                              "--margin-csv", str(HERE / "margin_daily.csv")],
                 HERE, failures)
        for name, csv in [("twse_breadth", HERE / "twse_breadth.csv"),
                          ("taifex_basis_oi", HERE / "taifex_basis_oi.csv")]:
            after = snapshot(csv)
            datasets[name]["after"] = after
            # 驗證：列數不得縮水、不得重複日、不得過期（>4 日曆天）
            if after["rows"] < datasets[name]["before"]["rows"]:
                failures.append(f"{name}: rows shrank "
                                f"{datasets[name]['before']['rows']}->{after['rows']}")
            if after.get("dup_dates"):
                failures.append(f"{name}: {after['dup_dates']} duplicate dates")
            if after["max_date"]:
                stale = (today - dt.date.fromisoformat(after["max_date"])).days
                datasets[name]["stale_calendar_days"] = stale
                if stale > 4:
                    failures.append(f"{name}: stale, max_date={after['max_date']} "
                                    f"({stale} calendar days before {today})")
                elif stale > 1 and today.weekday() < 5:
                    warnings.append(f"{name}: max_date={after['max_date']} "
                                    "(holiday or source not yet published)")
            # 最新列關鍵欄不得為空（缺值明示，不假造）
            df = pd.read_csv(csv)
            key_cols = (["advancers", "decliners", "taiex_close"]
                        if name == "twse_breadth" else
                        ["tx_close", "basis_pct", "pc_oi_ratio",
                         "fut_foreign_net_oi", "margin_bal"])
            nulls = [c for c in key_cols if c in df and pd.isna(df.iloc[-1][c])]
            if nulls:
                warnings.append(f"{name}: latest row {after['max_date']} null {nulls}")
            datasets[name]["latest_feature_available_at_cst"] = (
                str(df.iloc[-1]["feature_available_at_cst"])
                if "feature_available_at_cst" in df else None)
        # 子腳本 manifest 的 failures 明示為 warning（快取 fallback 時不假裝全成功；
        # 例：FinMind 402 限流時法人 OI 以 TAIFEX 主來源+快取續行）
        for mf in ("twse_breadth_manifest.json", "taifex_basis_oi.manifest.json"):
            try:
                man = json.loads((HERE / mf).read_text(encoding="utf-8"))
                sub = man.get("failures") or man.get("run", {}).get("failures") or []
                for s in sub:
                    warnings.append(f"{mf}: {s}")
            except Exception as e:  # noqa: BLE001
                warnings.append(f"{mf}: unreadable ({e})")

    if args.mode in ("night", "all"):
        datasets["tx_night"] = {"before": snapshot(root / "tx_night_features.csv")}
        datasets["tx_night"]["after"] = update_night(root, today, failures, warnings)
        after = datasets["tx_night"]["after"]
        if after.get("rows") and after["rows"] < datasets["tx_night"]["before"]["rows"]:
            failures.append("tx_night: rows shrank")

    status = {
        "mode": args.mode,
        "started_at_cst": started.isoformat(timespec="seconds"),
        "finished_at_cst": now_cst().isoformat(timespec="seconds"),
        "today_cst": str(today),
        "result": "fail" if failures else ("warn" if warnings else "ok"),
        "datasets": datasets,
        "warnings": warnings,
        "failures": failures,
        "note": "缺值保持缺失不假造；feature_available_at_cst 為保守可用時點，"
                "本 log 的 started/finished 為實際抓取存證。",
    }
    (HERE / "incremental_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    with (HERE / "incremental_log.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(status, ensure_ascii=False) + "\n")
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
