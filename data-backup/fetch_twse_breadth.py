#!/usr/bin/env python3
"""TWSE 市場廣度與量能歷史備援抓取（官方公開端點，免金鑰）。

來源（皆 www.twse.com.tw 官方 exchangeReport，2026-12-12 實測可用）：
  1) FMTQIK 市場成交資訊：以「月」為單位回傳該月每個交易日的
     成交股數/成交金額/成交筆數/加權指數/漲跌點數。用來 (a) 取得權威
     交易日清單（覆蓋率分母），(b) 量能欄位。
     GET https://www.twse.com.tw/exchangeReport/FMTQIK?response=json&date=YYYYMM01
  2) MI_INDEX type=MS（大盤統計資訊）：逐日回傳「大盤統計資訊」與
     「漲跌證券數合計」兩表，約 1.7KB/日（不含個股行情，勿用 ALL，
     那是 5.6MB/日且含 4 萬檔權證）。
     GET https://www.twse.com.tw/exchangeReport/MI_INDEX?response=json&date=YYYYMMDD&type=MS

廣度口徑：漲跌家數取「股票」欄（一般股票），不用「整體市場」——
整體市場含認購售權證（2026-12-11 整體下跌 9,384 家中股票僅 1,009 家，
其餘幾乎全是權證），拿來當廣度會被權證發行量污染。整體市場欄位另存
mkt_* 供對照。

防洩漏（硬規則，見 manifest）：
  - 本表為盤後資料。feature_available_at_cst 保守設交易日當日 15:30 CST
    （FMTQIK 註明外幣成交值以當日下午 3:30 公告匯率換算後加入成交金額，
    故成交金額定版不早於 15:30；漲跌家數收盤後即可知，但整列統一取
    最晚者）。此時點晚於當日盤前預測時點（08:30），故 date=t 的列
    絕不可用於 t 日盤前預測。
  - 歷史回補無法存證當年實際上線時間，因此模型使用時強制額外 lag 1 個
    交易日：origin D（盤前）只能用 date <= D-2（交易日）的列；待即時
    管線以實際抓取時間戳存證後，才可評估改用 D-1。

可重跑/增量：原始回應快取於 raw/twse_breadth/，已快取且可解析者不重抓
（--refresh 強制重抓；--refresh-recent-days N 重抓最近 N 個交易日以吸收
官方事後修正）。禮貌限速：預設每請求間隔 0.35s、單執行緒、失敗指數
退避重試 3 次；遇 HTTP 429 立即停止（不繞道）。

不改正式模型、不寫 Supabase、不含任何密鑰。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

CST = timezone(timedelta(hours=8))
BASE = "https://www.twse.com.tw/exchangeReport"
HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw" / "twse_breadth"
CSV_PATH = HERE / "twse_breadth.csv"
MANIFEST_PATH = HERE / "twse_breadth_manifest.json"

FIELDS = [
    "date",
    "trade_value", "trade_volume", "transactions",          # FMTQIK 全市場總計
    "stock_trade_value", "stock_trade_volume", "stock_transactions",  # 證券合計(1+6+14+15)
    "taiex_close", "taiex_change",
    "advancers", "decliners", "unchanged", "limit_up", "limit_down",  # 股票欄
    "no_trade", "no_comparison",
    "mkt_advancers", "mkt_decliners", "mkt_unchanged",
    "mkt_limit_up", "mkt_limit_down", "mkt_no_trade", "mkt_no_comparison",
    "feature_available_at_cst", "source_url", "fetched_at",
]


def parse_int(s) -> int | None:
    if s is None:
        return None
    s = str(s).replace(",", "").strip()
    if s in ("", "--", "-"):
        return None
    return int(float(s))


def parse_float(s) -> float | None:
    if s is None:
        return None
    s = str(s).replace(",", "").strip()
    if s in ("", "--", "-"):
        return None
    return float(s)


def roc_to_date(s: str) -> date:
    """'115/12/01' -> date(2026,12,1)"""
    y, m, d = s.strip().split("/")
    return date(int(y) + 1911, int(m), int(d))


class Fetcher:
    def __init__(self, delay: float):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
            "Accept": "application/json",
        })
        self.requests_made = 0
        self.cache_hits = 0
        self.failures: list[dict] = []

    def get_json(self, url: str, cache_path: Path, refresh: bool) -> tuple[dict | None, str]:
        """回傳 (json, fetched_at_iso)。快取命中時 fetched_at = 快取檔 mtime。"""
        if cache_path.exists() and not refresh:
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                self.cache_hits += 1
                fetched = datetime.fromtimestamp(cache_path.stat().st_mtime, CST)
                return data, fetched.isoformat(timespec="seconds")
            except (json.JSONDecodeError, OSError):
                pass  # 快取損壞 -> 重抓
        last_err = ""
        for attempt in range(3):
            try:
                if self.requests_made:
                    time.sleep(self.delay)
                resp = self.session.get(url, timeout=30)
                self.requests_made += 1
                if resp.status_code == 429:
                    raise SystemExit(f"HTTP 429 rate-limited by TWSE at {url}; "
                                     "stopping (do not retry around it). "
                                     "Re-run later; cache makes it incremental.")
                resp.raise_for_status()
                data = resp.json()
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(f".tmp{os.getpid()}")
                tmp.write_text(resp.text, encoding="utf-8")
                tmp.replace(cache_path)
                return data, datetime.now(CST).isoformat(timespec="seconds")
            except SystemExit:
                raise
            except Exception as e:  # noqa: BLE001 - 記錄後退避重試
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(2 ** attempt * 2)
        self.failures.append({"url": url, "error": last_err})
        return None, ""


def month_starts(start: date, end: date):
    cur = date(start.year, start.month, 1)
    while cur <= end:
        yield cur
        cur = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)


def fetch_fmtqik(f: Fetcher, start: date, end: date, refresh: bool) -> dict[date, dict]:
    """回傳 {交易日: 量能列}。FMTQIK 一次回一整月。"""
    out: dict[date, dict] = {}
    # 增量修正（2026-12-12）：當月與前一月 FMTQIK 強制重抓，否則月檔快取
    # 會凍結在月初抓取當下、新交易日永遠進不來（前一月為吸收官方修正）。
    cur_month = end.replace(day=1)
    prev_month = (cur_month - timedelta(days=1)).replace(day=1)
    for ms in month_starts(start, end):
        url = f"{BASE}/FMTQIK?response=json&date={ms:%Y%m%d}"
        data, _ = f.get_json(url, RAW_DIR / f"fmtqik_{ms:%Y%m}.json",
                             refresh or ms >= prev_month)
        if not data or data.get("stat") != "OK":
            print(f"  FMTQIK {ms:%Y-%m}: no data ({(data or {}).get('stat')})", flush=True)
            continue
        for row in data.get("data", []):
            d = roc_to_date(row[0])
            if start <= d <= end:
                out[d] = {
                    "trade_volume": parse_int(row[1]),
                    "trade_value": parse_int(row[2]),
                    "transactions": parse_int(row[3]),
                    "taiex_close": parse_float(row[4]),
                    "taiex_change": parse_float(row[5]),
                }
    return out


_BREADTH_RE = re.compile(r"^\s*([\d,]+)\s*(?:\(([\d,]+)\))?\s*$")


def _breadth_pair(s: str) -> tuple[int | None, int | None]:
    """'1,037(31)' -> (1037, 31)；'158' -> (158, None)"""
    m = _BREADTH_RE.match(str(s))
    if not m:
        return None, None
    return parse_int(m.group(1)), parse_int(m.group(2))


def parse_mi_index_ms(data: dict) -> dict | None:
    """解析 MI_INDEX type=MS 的大盤統計 + 漲跌證券數合計。無資料回 None。"""
    stats, breadth = None, None
    for t in data.get("tables", []):
        title = t.get("title") or ""
        if "大盤統計資訊" in title:
            stats = t
        elif "漲跌證券數合計" in title:
            breadth = t
    if not stats or not breadth or not breadth.get("data"):
        return None
    out: dict = {}
    for row in stats["data"]:
        label = str(row[0])
        if label.startswith("證券合計"):
            out["stock_trade_value"] = parse_int(row[1])
            out["stock_trade_volume"] = parse_int(row[2])
            out["stock_transactions"] = parse_int(row[3])
        elif label.startswith("總計"):
            out["_total_value"] = parse_int(row[1])  # 與 FMTQIK 交叉核對用，不輸出
    keymap = {"上漲": ("advancers", "limit_up", "mkt_advancers", "mkt_limit_up"),
              "下跌": ("decliners", "limit_down", "mkt_decliners", "mkt_limit_down"),
              "持平": ("unchanged", None, "mkt_unchanged", None),
              "未成交": ("no_trade", None, "mkt_no_trade", None),
              "無比價": ("no_comparison", None, "mkt_no_comparison", None)}
    for row in breadth["data"]:
        label = re.sub(r"\(.*\)", "", str(row[0])).strip()
        if label not in keymap:
            continue
        k_stock, k_stock_lim, k_mkt, k_mkt_lim = keymap[label]
        mkt, mkt_lim = _breadth_pair(row[1])    # 整體市場（含權證）
        stock, stock_lim = _breadth_pair(row[2])  # 股票
        out[k_stock], out[k_mkt] = stock, mkt
        if k_stock_lim:
            out[k_stock_lim], out[k_mkt_lim] = stock_lim, mkt_lim
    return out if "advancers" in out else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default=datetime.now(CST).date().isoformat())
    ap.add_argument("--delay", type=float, default=0.35, help="每請求間隔秒數（禮貌限速）")
    ap.add_argument("--refresh", action="store_true", help="忽略快取全部重抓")
    ap.add_argument("--refresh-recent-days", type=int, default=0,
                    help="重抓最近 N 個交易日的 MI_INDEX（吸收官方修正）")
    ap.add_argument("--limit", type=int, default=0, help="最多抓 N 個交易日（測試用）")
    args = ap.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    f = Fetcher(args.delay)
    run_started = datetime.now(CST)

    print(f"[1/2] FMTQIK 月量能 {start}..{end}", flush=True)
    fmtqik = fetch_fmtqik(f, start, end, args.refresh)
    trading_days = sorted(fmtqik)
    print(f"  交易日 {len(trading_days)} 天"
          f"（{trading_days[0]}..{trading_days[-1]}）" if trading_days else "  無交易日",
          flush=True)
    if args.limit:
        trading_days = trading_days[-args.limit:]
    refresh_set = set(trading_days[-args.refresh_recent_days:]) if args.refresh_recent_days else set()

    print(f"[2/2] MI_INDEX type=MS 逐日廣度（{len(trading_days)} 日）", flush=True)
    rows: list[dict] = []
    missing: list[str] = []
    total_mismatch = 0
    for i, d in enumerate(trading_days, 1):
        url = f"{BASE}/MI_INDEX?response=json&date={d:%Y%m%d}&type=MS"
        data, fetched_at = f.get_json(
            url, RAW_DIR / f"mi_index_ms_{d:%Y%m%d}.json",
            refresh=args.refresh or d in refresh_set)
        parsed = parse_mi_index_ms(data) if data else None
        if parsed is None:
            missing.append(d.isoformat())
            continue
        if parsed.pop("_total_value", None) not in (None, fmtqik[d]["trade_value"]):
            total_mismatch += 1
        row = {"date": d.isoformat(), **fmtqik[d], **parsed,
               "feature_available_at_cst": f"{d.isoformat()}T15:30:00+08:00",
               "source_url": url, "fetched_at": fetched_at}
        rows.append({k: row.get(k) for k in FIELDS})
        if i % 200 == 0 or i == len(trading_days):
            print(f"  {i}/{len(trading_days)} rows={len(rows)} missing={len(missing)} "
                  f"req={f.requests_made} cache={f.cache_hits}", flush=True)

    rows.sort(key=lambda r: r["date"])
    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    null_counts = {k: sum(1 for r in rows if r.get(k) is None) for k in FIELDS}
    _universe = [sum(r[k] or 0 for k in ("advancers", "decliners", "unchanged",
                                         "no_trade", "no_comparison")) for r in rows]
    validation = {
        "duplicate_dates": len(rows) - len({r["date"] for r in rows}),
        "limit_exceeds_adv_dec_days": sum(
            1 for r in rows if (r["limit_up"] or 0) > (r["advancers"] or 0)
            or (r["limit_down"] or 0) > (r["decliners"] or 0)),
        "stock_universe_first_last_min_max": (
            [_universe[0], _universe[-1], min(_universe), max(_universe)] if rows else None),
        "note": "股票宇宙 = 漲+跌+平+未成交+無比價，應隨上市家數緩升（2018 約 906 -> 2026 約 1,085）；跳變表示口徑變更需查 raw。",
    }
    manifest = {
        "dataset": "twse_breadth",
        "generated_at": datetime.now(CST).isoformat(timespec="seconds"),
        "run": {"started_at": run_started.isoformat(timespec="seconds"),
                "requested_range": [start.isoformat(), end.isoformat()],
                "requests_made": f.requests_made, "cache_hits": f.cache_hits,
                "delay_seconds": args.delay, "failures": f.failures},
        "rows": len(rows),
        "date_range": [rows[0]["date"], rows[-1]["date"]] if rows else None,
        "trading_days_in_range_fmtqik": len(trading_days),
        "coverage_vs_fmtqik_trading_days": (len(rows) / len(trading_days)) if trading_days else None,
        "missing_dates": missing,
        "null_counts": null_counts,
        "validation": validation,
        "cross_check": {
            "fmtqik_trade_value_vs_mi_index_total_mismatch_days": total_mismatch,
            "note": "FMTQIK 成交金額應等於 MI_INDEX 大盤統計「總計(1~15)」成交金額；"
                    "不一致天數應為 0，非 0 表示官方口徑/修正差異，需人工看 raw 快取。"},
        "sources": [
            {"name": "TWSE FMTQIK 市場成交資訊（官方，免金鑰）",
             "url_template": f"{BASE}/FMTQIK?response=json&date={{YYYYMM}}01",
             "granularity": "一次回一整月每個交易日",
             "provides": "trade_value/trade_volume/transactions/taiex_close/taiex_change + 交易日清單"},
            {"name": "TWSE MI_INDEX type=MS 大盤統計資訊（官方，免金鑰）",
             "url_template": f"{BASE}/MI_INDEX?response=json&date={{YYYYMMDD}}&type=MS",
             "granularity": "逐日，約 1.7KB/日",
             "provides": "漲跌證券數合計（股票欄與整體市場欄）、證券合計成交量值"},
        ],
        "endpoint_availability_2026_12_12": {
            "FMTQIK": "可用；2018-01 與 2026-12 格式一致（民國年日期、千分位字串）",
            "MI_INDEX_type_MS": "可用；2015/2018/2020/2026 抽測格式一致；非交易日回 stat=很抱歉，沒有符合條件的資料",
            "MI_INDEX_type_ALL": "可用但 5.6MB/日（含 4 萬檔權證個股行情），本任務不用",
            "rate_limit": "單執行緒 + 請求間隔（預設 0.35s，本次回補用 0.15s 加上約 0.8s 延遲、約 1 req/s）實跑未被擋；遇 429 腳本立即停止、靠快取續跑",
        },
        "field_definitions": {
            "date": "交易日（Asia/Taipei）",
            "trade_value": "全市場成交金額（元，FMTQIK；含大盤/零股/盤後定價/鉅額，不含拍賣標購；外幣成交值以當日 15:30 匯率換算）",
            "trade_volume": "全市場成交股數（股，FMTQIK；含 ETF/權證股數，量能特徵優先用 trade_value 或 stock_trade_value）",
            "transactions": "全市場成交筆數（FMTQIK）",
            "stock_trade_value/volume/transactions": "MI_INDEX 證券合計(1+6+14+15)：一般股票+變更交易+創新板，不含 ETF/權證/TDR",
            "taiex_close/taiex_change": "發行量加權股價指數收盤與漲跌點數（FMTQIK，交叉核對用）",
            "advancers/decliners/unchanged": "上漲/下跌/持平家數，MI_INDEX 漲跌證券數合計之「股票」欄（不含 ETF/權證）",
            "limit_up/limit_down": "漲停/跌停家數（股票欄括號內數字，為 advancers/decliners 的子集）",
            "no_trade/no_comparison": "未成交/無比價家數（股票欄；無比價多為新上市/恢復交易等無前收盤基準者）",
            "mkt_*": "同上但為「整體市場」欄（含權證/ETF），僅供對照，勿直接當廣度特徵",
            "feature_available_at_cst": "保守可用時點：交易日當日 15:30 CST（見 anti_leakage）",
            "source_url": "該列 MI_INDEX 原始請求 URL（量能欄來自同日所屬月 FMTQIK）",
            "fetched_at": "實際抓取時間（快取命中時為快取檔 mtime）；歷史回補時間，非當年公布時間",
        },
        "anti_leakage": {
            "feature_available_at_basis": "盤後統計；FMTQIK 註明外幣成交值以當日下午 3:30 公告匯率換算後加入成交金額，故整列保守取當日 15:30 CST，晚於當日盤前預測時點 08:30，date=t 的列不可用於 t 日盤前預測。",
            "model_use_rule": "歷史回補無法存證當年實際上線時間，模型使用時強制額外 lag 1 個交易日：origin D 盤前只能用 date <= D-2（交易日）的列。待即時管線逐日以 fetched_at 存證公布時點後，才可評估放寬為 D-1，並須以 +1 日 lag 版做敏感度對照。",
            "holdout": "本資料集為原始市場統計，未用已消耗 holdout 做任何選擇；使用端仍須遵守 holdout 排除規則。",
        },
        "new_high_low_assessment": {
            "status": "未建（不假造）；以下為方法評估",
            "method": "逐日抓 MI_INDEX type=ALLBUT0999（每日收盤行情，約 250KB/日、約 1,400 檔）或 STOCK_DAY_ALL，逐檔以還原權息收盤價算 60 日/52 週新高新低與站上 MA20/60 比例。",
            "point_in_time_universe": "逐日快照本身即 PIT 上市清單：當日檔案含當日所有上市證券（含日後下市者），以快照為準即無 survivorship 洩漏；嚴禁以今日存活清單回算歷史。須先定義股票宇宙（排除 ETF/ETN/TDR/受益證券/特別股等，以證券代號與名稱規則或 TWSE 上市清單分類欄位判定，並記錄口徑變更點）。",
            "adjusted_price_problem": "ALLBUT0999 為未還原價，除權息日會假性跌破均線/新低；須以 TWSE 除權除息計算結果表（TWT49U）或還原權息股價資料建還原價序列後再算新高/均線，否則新高家數在除息季系統性低估。",
            "cost_estimate": "以 2018-2026 約 2,180 交易日計：約 2,180 次請求（同本腳本限速約 30 分鐘）、原始快取約 550MB、解析後個股日列約 300 萬列；計算本身 trivial，主要成本在請求、儲存與還原價建置。建議另開 fetch_twse_stock_day.py 分段回補並先驗證還原價口徑，再產出 nh_nl/pct_above_ma 欄位併入本表。",
        },
        "backup_source_suggestions": [
            "TWSE OpenAPI（openapi.twse.com.tw）：/v1/exchangeReport/FMTQIK、/v1/exchangeReport/MI_INDEX 等，欄位口徑需逐一核對後才可替代",
            "TPEx 上櫃資料為另一市場，不可混入上市廣度；若要全台股廣度須另建 tpex_breadth 並明示合併口徑",
            "FinMind TaiwanStockTotalReturnIndex/TaiwanStockPrice 等第三方彙整可作交叉核對，不作主來源（口徑與修訂政策不透明）",
            "本機 raw/twse_breadth/ 快取即第一層備援：官方端點改版/下線時可由快取重建 CSV（重跑本腳本、全 cache hit）",
        ],
        "resume_command": "python3 fetch_twse_breadth.py --start 2018-01-01  # 增量：已快取不重抓；--refresh-recent-days 5 吸收官方修正",
        "limitations": [
            "漲跌家數口徑隨上市家數成長而擴大，特徵化時應正規化為比例/淨廣度比，勿用原始家數水準跨年比較",
            "創新板（2021 起）計入證券合計與股票家數，2021 前後口徑微變（家數影響小）",
            "fetched_at 為回補抓取時間，不證明歷史公布時點（見 anti_leakage 的 lag 規則）",
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done rows={len(rows)} missing={len(missing)} req={f.requests_made} "
          f"cache={f.cache_hits} failures={len(f.failures)}")
    print(f"  {CSV_PATH}\n  {MANIFEST_PATH}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
