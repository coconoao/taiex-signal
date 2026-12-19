#!/usr/bin/env python3
"""L1 盤中失效 shadow poller（Claude 子代理寫，Muse 主代理驗證，2026-12-19）。

登記：藍 2026-12-19 批准，2026-12-21（週一）起生效；部署未批。
模式：交易日盤中每 5 分鐘一版、五組 A-E 各一列 append-only 落
shadow/records/intraday_invalidation_shadow.jsonl。只記錄、不否決盤前
訊號、不上畫面、不寫 Supabase、不回填。

資料來源：
- 五組 pred：shadow/records/shadow_daily.jsonl 當日 formal prediction 列
  （A-D: pred_{a,b,c,d}_d1，E: pred_e_m1_d1；base_close = 昨收）。
  當日 formal 列缺席 -> 不落列、回報 no_formal_row（不假造 pred）。
- 行情：Fugle IX0001 quote（openPrice/highPrice/lowPrice/closePrice/
  previousClose/lastUpdated）。三種取得方式擇一：
  --quote-json FILE（測試/Actions 預抓）、--fugle-helper PATH（本地
  connector helper，憑證不進程式）、環境變數 FUGLE_API_KEY（Actions
  secrets 直接打 api.fugle.tw；key 只進 header、不印出）。

守衛（任一不過不落列，stdout 印 JSON 狀態）：
- origin < 2026-12-21 -> before_effective（--replay 除外，replay 只寫
  --out 指定檔、永不寫正式 records）
- 非盤中時段 09:00-13:30 Asia/Taipei -> out_of_session
- quote date != origin -> quote_date_mismatch（假日/舊資料）
- 同 (origin, group, slot) 已存在 -> already_recorded（冪等跳過）
slot = 現在時刻向下取整到 5 分鐘（ts 欄位）；data_age_sec 由
lastUpdated（微秒 epoch）換算，>180s 的列照落但標 stale 不觸發
（intraday_invalidation 既有口徑）。

用法：
  python3 shadow/intraday_poller.py --once --fugle-helper <path>
  python3 shadow/intraday_poller.py --loop --fugle-helper <path>   # 本地 cron 用，跑到 13:35
  python3 shadow/intraday_poller.py --replay-2026-12-18 --out /tmp/replay.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time as time_mod
import urllib.request
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from intraday_invalidation_shadow import (  # noqa: E402
    GROUPS, REGISTRATION, make_shadow_row, replay_2026_12_18)

TZ = ZoneInfo("Asia/Taipei")
EFFECTIVE_FROM = REGISTRATION["effective_from"]  # "2026-12-21"
SESSION_START, SESSION_END = time(9, 0), time(13, 30)
DEFAULT_SHADOW_DAILY = HERE / "records" / "shadow_daily.jsonl"
DEFAULT_OUT = HERE / "records" / "intraday_invalidation_shadow.jsonl"
PRED_FIELDS = {"A": "pred_a_d1", "B": "pred_b_d1", "C": "pred_c_d1",
               "D": "pred_d_d1", "E": "pred_e_m1_d1"}


def load_formal_preds(shadow_daily: Path, origin: str):
    """回傳 ({group: pred}, base_close) 或 (None, reason)。"""
    if not shadow_daily.exists():
        return None, f"shadow_daily 不存在: {shadow_daily}"
    row = None
    for line in shadow_daily.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if (r.get("kind") == "prediction" and r.get("record_status") == "formal"
                and r.get("forecast_origin") == origin):
            row = r  # append-only 取最後一列 formal（同日不應重複）
    if row is None:
        return None, f"{origin} 無 formal prediction 列"
    preds = {}
    for g, field in PRED_FIELDS.items():
        v = row.get(field)
        if v is None:
            return None, f"{origin} formal 列缺 {field}"
        preds[g] = float(v)
    if not row.get("base_close"):
        return None, f"{origin} formal 列缺 base_close"
    return (preds, float(row["base_close"])), None


def fetch_quote(*, quote_json=None, fugle_helper=None, env=None):
    if quote_json:
        data = json.loads(Path(quote_json).read_text(encoding="utf-8"))
        return data.get("data", data)
    if fugle_helper:
        out = subprocess.run(
            [sys.executable, str(fugle_helper), "stock-quote", "IX0001"],
            capture_output=True, text=True, timeout=60, check=True)
        data = json.loads(out.stdout)
        if data.get("status") != 200:
            raise RuntimeError(f"Fugle helper status={data.get('status')}")
        return data["data"]
    key = (env or os.environ).get("FUGLE_API_KEY")
    if not key:
        raise RuntimeError("無 quote 來源：需 --quote-json / --fugle-helper / FUGLE_API_KEY")
    req = urllib.request.Request(
        "https://api.fugle.tw/marketdata/v1.0/stock/intraday/quote/IX0001",
        headers={"Accept": "application/json", "X-API-KEY": key})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def slot_ts(now: datetime) -> str:
    floored = now.replace(minute=now.minute - now.minute % 5, second=0, microsecond=0)
    return floored.isoformat()


def existing_keys(out_path: Path):
    keys = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r.get("forecast_origin"), r.get("group"), r.get("ts")))
    return keys


def poll_once(*, now: datetime, quote: dict, shadow_daily: Path,
              out_path: Path) -> dict:
    origin = now.date().isoformat()
    if origin < EFFECTIVE_FROM:
        return {"status": "before_effective", "origin": origin,
                "effective_from": EFFECTIVE_FROM, "rows_written": 0}
    if not (SESSION_START <= now.time() <= SESSION_END):
        return {"status": "out_of_session", "origin": origin,
                "now": now.isoformat(), "rows_written": 0}
    if quote.get("date") != origin:
        return {"status": "quote_date_mismatch", "origin": origin,
                "quote_date": quote.get("date"), "rows_written": 0}
    loaded, reason = load_formal_preds(shadow_daily, origin)
    if loaded is None:
        return {"status": "no_formal_row", "origin": origin,
                "reason": reason, "rows_written": 0}
    preds, base_close = loaded
    ts = slot_ts(now)
    keys = existing_keys(out_path)
    if all((origin, g, ts) in keys for g in GROUPS):
        return {"status": "already_recorded", "origin": origin, "ts": ts,
                "rows_written": 0}
    price = quote.get("closePrice") or quote.get("lastPrice")
    if not price:
        return {"status": "no_price", "origin": origin, "rows_written": 0}
    age = None
    if quote.get("lastUpdated"):
        age = max(0.0, now.timestamp() - float(quote["lastUpdated"]) / 1e6)
    rows = [make_shadow_row(
        origin=origin, group=g, ts=ts, pred_return=preds[g],
        prev_close=base_close, price=float(price),
        open_price=quote.get("openPrice"), high_price=quote.get("highPrice"),
        low_price=quote.get("lowPrice"), data_age_sec=age)
        for g in GROUPS if (origin, g, ts) not in keys]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"status": "recorded", "origin": origin, "ts": ts,
            "rows_written": len(rows), "price": float(price),
            "data_age_sec": age,
            "alignment": {r["group"]: r["alignment_status"] for r in rows},
            "invalidated": [r["group"] for r in rows if r["invalidated"]]}


def replay(out_path: Path, shadow_daily: Path) -> dict:
    """12/18 重播 dry-run：pred 取 shadow formal 列，行情取登記文件已知值。
    只寫 --out 指定檔，標記 replay，不進正式 records、不計分。"""
    loaded, reason = load_formal_preds(shadow_daily, "2026-12-18")
    if loaded is None:
        return {"status": "no_formal_row", "reason": reason, "rows_written": 0}
    preds, _ = loaded
    rows = replay_2026_12_18(preds)
    for r in rows:
        r["replay"] = True
        r["replay_note"] = "dry-run 重播，不進正式 shadow 計分"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"status": "replayed", "origin": "2026-12-18",
            "rows_written": len(rows), "out": str(out_path),
            "alignment": {r["group"]: r["alignment_status"] for r in rows},
            "invalidated": [r["group"] for r in rows if r["invalidated"]],
            "triggered_codes": {r["group"]: r["triggered_codes"] for r in rows}}


def loop(*, shadow_daily: Path, out_path: Path, quote_kwargs: dict,
         max_iterations: int | None = None) -> dict:
    """本地 cron 模式：每 5 分鐘一版直到 13:35。單版失敗不中斷整日，
    錯誤印出並繼續下一版（缺版在計分時看得出來，不假造補列）。"""
    summary = {"recorded_slots": [], "skipped": [], "errors": []}
    n = 0
    while True:
        now = datetime.now(TZ)
        if now.time() > time(13, 35) or (max_iterations and n >= max_iterations):
            break
        try:
            quote = fetch_quote(**quote_kwargs)
            res = poll_once(now=now, quote=quote, shadow_daily=shadow_daily,
                            out_path=out_path)
        except Exception as exc:  # noqa: BLE001 - 記錄後繼續下一版
            res = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(res, ensure_ascii=False), flush=True)
        if res["status"] == "recorded":
            summary["recorded_slots"].append(res["ts"])
        elif res["status"] == "error":
            summary["errors"].append(res["error"])
        else:
            summary["skipped"].append(res["status"])
        n += 1
        if max_iterations and n >= max_iterations:
            break
        nxt = (now.replace(second=0, microsecond=0)
               + timedelta(minutes=5 - now.minute % 5))
        time_mod.sleep(max(1.0, (nxt - datetime.now(TZ)).total_seconds()))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="L1 盤中失效 shadow poller（只記錄）")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--loop", action="store_true")
    mode.add_argument("--replay-2026-12-18", action="store_true")
    ap.add_argument("--shadow-daily", type=Path, default=DEFAULT_SHADOW_DAILY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--quote-json", type=Path, default=None)
    ap.add_argument("--fugle-helper", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.replay_2026_12_18:
        if a.out == DEFAULT_OUT:
            ap.error("replay 不得寫正式 records，請用 --out 指定暫存檔")
        print(json.dumps(replay(a.out, a.shadow_daily), ensure_ascii=False, indent=2))
        return 0
    qk = {"quote_json": a.quote_json, "fugle_helper": a.fugle_helper}
    if a.loop:
        print(json.dumps(loop(shadow_daily=a.shadow_daily, out_path=a.out,
                              quote_kwargs=qk), ensure_ascii=False, indent=2))
        return 0
    quote = fetch_quote(**qk)
    res = poll_once(now=datetime.now(TZ), quote=quote,
                    shadow_daily=a.shadow_daily, out_path=a.out)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
