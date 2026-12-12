#!/usr/bin/env python3
"""
scripts/fetch_taifex_night_features.py

Fetch TAIFEX TX (台指期) regular & after-hours (夜盤) daily data from 2017-05-15,
compute same-contract overnight gap/return features aligned to pre-market 08:30 CST
on trading day D without look-ahead bias or rollover price jumps.

Dependencies: Python standard library + pandas only.
"""

import argparse
import calendar as pycal
import datetime as dt
import io
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Configurable Constants (VERIFY ENDPOINT / FORM PARAMS AGAINST LIVE TAIFEX)
# ---------------------------------------------------------------------------
TAIFEX_DOWNLOAD_URL = "https://www.taifex.com.tw/cht/3/futDataDown"
TAIFEX_DEFAULT_FORM = {
    "down_type": "1",          # 1 = daily trading data (verify if TAIFEX updates form)
    "commodity_id": "TX",      # 台股期貨
    "commodity_id2": "",
    "market_code": "0",        # 0 = all sessions (一般 + 盤後), verify if split
}
USER_AGENT = "Mozilla/5.0 (compatible; taiex-signal-research/1.0)"
DEFAULT_START = "2017-05-15"   # TAIFEX after-hours launch date

COL_ALIASES: Dict[str, List[str]] = {
    "date": ["交易日期", "日期", "Date", "trade_date"],
    "contract": ["契約", "商品代號", "Contract", "commodity_id"],
    "expiry": ["到期月份(週別)", "到期月份", "交割年月", "ContractMonth", "expiry"],
    "session": ["交易時段", "時段", "TradingSession", "session"],
    "open": ["開盤價", "開盤", "Open", "open"],
    "close": ["收盤價", "收盤", "Close", "close"],
    "volume": ["成交量", "Volume", "volume"],
}
NIGHT_SESSION_TAGS = {"盤後", "after_market", "night", "ah"}
REGULAR_SESSION_TAGS = {"一般", "regular", "position", "day"}


# ---------------------------------------------------------------------------
# 1. HTTP Fetcher with Monthly Batching, Cache & Backoff
# ---------------------------------------------------------------------------
def iter_month_ranges(start_date: dt.date, end_date: dt.date) -> List[Tuple[dt.date, dt.date]]:
    ranges = []
    cur = dt.date(start_date.year, start_date.month, 1)
    while cur <= end_date:
        last_day = pycal.monthrange(cur.year, cur.month)[1]
        m_start = max(cur, start_date)
        m_end = min(dt.date(cur.year, cur.month, last_day), end_date)
        ranges.append((m_start, m_end))
        cur = dt.date(cur.year + (cur.month == 12), (cur.month % 12) + 1, 1)
    return ranges


def decode_taifex_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp950", "big5", "utf-8"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def fetch_month_raw(
    m_start: dt.date,
    m_end: dt.date,
    cache_dir: Path,
    sleep_sec: float = 1.5,
    max_retries: int = 3,
) -> Optional[str]:
    cache_file = cache_dir / f"tx_{m_start:%Y%m%d}_{m_end:%Y%m%d}.csv"
    if cache_file.exists() and cache_file.stat().st_size > 50:
        return decode_taifex_bytes(cache_file.read_bytes())

    payload = dict(TAIFEX_DEFAULT_FORM)
    payload["queryStartDate"] = m_start.strftime("%Y/%m/%d")
    payload["queryEndDate"] = m_end.strftime("%Y/%m/%d")
    data = urllib.parse.urlencode(payload).encode("utf-8")

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                TAIFEX_DOWNLOAD_URL,
                data=data,
                headers={"User-Agent": USER_AGENT},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_bytes = resp.read()
            text = decode_taifex_bytes(raw_bytes)
            if "<html" in text.lower() and "交易日期" not in text:
                raise ValueError("Received HTML instead of CSV (rate-limited or invalid form params)")
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(raw_bytes)
            time.sleep(sleep_sec)
            return text
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            wait = sleep_sec * (2 ** (attempt - 1))
            print(f"[WARN] {m_start}~{m_end} attempt {attempt}/{max_retries} failed: {exc}; sleep {wait:.1f}s")
            time.sleep(wait)
    print(f"[ERROR] Graceful skip for {m_start}~{m_end} after {max_retries} failed attempts.")
    return None


# ---------------------------------------------------------------------------
# 2. CSV Parsing & Normalization
# ---------------------------------------------------------------------------
def _resolve_col(df_cols: List[str], logical_name: str) -> str:
    stripped = {c.strip(): c for c in df_cols}
    for alias in COL_ALIASES[logical_name]:
        if alias in stripped:
            return stripped[alias]
    raise KeyError(f"Cannot find column for '{logical_name}' in {list(df_cols)}")


def _clean_num(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.replace(",", "", regex=False).str.strip()
    s = s.replace({"-": None, "--": None, "": None, "nan": None, "None": None})
    return pd.to_numeric(s, errors="coerce")


def _normalize_expiry(val: object) -> str:
    """Extract standard YYYYMM contract month; return '' for weekly or invalid contracts."""
    txt = str(val).strip()
    if "W" in txt.upper() or "/" in txt:
        return ""  # Exclude weekly contracts if mixed in
    digits = re.sub(r"\D", "", txt)
    return digits[:6] if len(digits) >= 6 else ""


def parse_taifex_csv_text(csv_text: str) -> pd.DataFrame:
    # Live TAIFEX rows carry one trailing comma (20 fields vs 19 header cols,
    # verified 2026-12-12 probe 2025-11-03..14); strip it or pandas shifts
    # every column. Only strip when a data line has exactly one extra field.
    lines = csv_text.splitlines()
    if len(lines) > 1:
        n_header = lines[0].count(",")
        lines = [lines[0]] + [
            ln[:-1] if ln.endswith(",") and ln.count(",") == n_header + 1 else ln
            for ln in lines[1:]
        ]
        csv_text = "\n".join(lines)
    df = pd.read_csv(io.StringIO(csv_text))
    if df.empty:
        return pd.DataFrame()

    c_date = _resolve_col(df.columns, "date")
    c_contract = _resolve_col(df.columns, "contract")
    c_expiry = _resolve_col(df.columns, "expiry")
    c_session = _resolve_col(df.columns, "session")
    c_open = _resolve_col(df.columns, "open")
    c_close = _resolve_col(df.columns, "close")
    has_vol = any(a in [x.strip() for x in df.columns] for a in COL_ALIASES["volume"])
    c_vol = _resolve_col(df.columns, "volume") if has_vol else None

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df[c_date].astype(str).str.strip(), errors="coerce").dt.normalize()
    out["contract"] = df[c_contract].astype(str).str.strip().str.upper()
    out["contract_month"] = df[c_expiry].map(_normalize_expiry)
    sess_raw = df[c_session].astype(str).str.strip().str.lower()
    out["session"] = sess_raw.map(
        lambda x: "night" if x in NIGHT_SESSION_TAGS else ("regular" if x in REGULAR_SESSION_TAGS else "other")
    )
    out["open"] = _clean_num(df[c_open])
    out["close"] = _clean_num(df[c_close])
    out["volume"] = _clean_num(df[c_vol]).fillna(0.0) if c_vol else 0.0

    # Keep only TX monthly futures in regular/night sessions
    out = out[
        (out["contract"] == "TX")
        & (out["contract_month"].str.len() == 6)
        & (out["session"].isin(["regular", "night"]))
        & out["date"].notna()
    ].copy()
    return out


# ---------------------------------------------------------------------------
# 3. Same-Contract Front-Month Selection & Leak-Free Feature Engineering
# ---------------------------------------------------------------------------
def build_features(
    raw_tx: pd.DataFrame,
    calendar_dates: Optional[pd.DatetimeIndex] = None,
) -> pd.DataFrame:
    """
    Build pre-market (08:30 CST on day D) TX night-session features.

    Anti-Leakage & Edge-Case Guarantees:
    1. TAIFEX stamps after-hours trading (15:00 on D-1 to 05:00 on D) with trading date D.
       At 08:30 CST on day D, night session for date D has ALREADY closed at 05:00 CST.
       Therefore, row indexed by D directly uses night session stamped D (NO extra shift).
    2. Rollover Handling (3rd Wednesday settlement & post-missing-night rollover):
       - Front-month contract on date D is selected as the nearest contract_month >= YYYYMM(D)
         with valid positive prices.
       - Denominator is strictly matched on (prev_trade_date, contract_month) in regular session.
       - `is_rollover_night` checks both `prev_night_contract = contract_month.ffill().shift(1)`
         (surviving missing night days) and `reg_front_month` on `prev_trade_date`, while requiring
         current day's `contract_month` to be non-null so missing-night days are never flagged.
    3. Missing Night Session or Missing Prior Same-Contract Regular Close:
       - If night session is missing OR prior trading day lacks a valid same-contract regular
         close (e.g. unaligned calendar date or newly listed contract's first night),
         `has_night_session` is set to 0 and returns/gaps are filled with 0.0 (NEVER ffilled).
    """
    reg = raw_tx[raw_tx["session"] == "regular"].copy()
    ngt = raw_tx[raw_tx["session"] == "night"].copy()

    if reg.empty:
        raise ValueError("No regular-session TX rows found; cannot build calendar or denominator.")

    # Master trading calendar
    if calendar_dates is None:
        cal_idx = pd.DatetimeIndex(sorted(reg["date"].unique()), name="date")
    else:
        cal_idx = pd.DatetimeIndex(sorted(pd.to_datetime(calendar_dates).normalize().unique()), name="date")

    cal_df = pd.DataFrame({"date": cal_idx})
    cal_df["prev_trade_date"] = cal_df["date"].shift(1)

    # Regular-session front month on each date (nearest contract_month >= YYYYMM)
    reg_valid = reg[reg["close"].notna() & (reg["close"] > 0)].copy()
    reg_valid["ym"] = reg_valid["date"].dt.strftime("%Y%m")
    reg_active = reg_valid[reg_valid["contract_month"] >= reg_valid["ym"]].sort_values(
        ["date", "contract_month", "volume"], ascending=[True, True, False]
    )
    reg_front = reg_active.drop_duplicates(subset=["date"], keep="first")[["date", "contract_month"]].rename(
        columns={"contract_month": "reg_front_month"}
    )

    # Night-session front month on each date D (already stamped D by TAIFEX)
    ngt_valid = ngt[
        ngt["close"].notna() & (ngt["close"] > 0) & ngt["open"].notna() & (ngt["open"] > 0)
    ].copy()
    ngt_valid["ym"] = ngt_valid["date"].dt.strftime("%Y%m")
    ngt_active = ngt_valid[ngt_valid["contract_month"] >= ngt_valid["ym"]].sort_values(
        ["date", "contract_month", "volume"], ascending=[True, True, False]
    )
    ngt_front = ngt_active.drop_duplicates(subset=["date"], keep="first")[
        ["date", "contract_month", "open", "close"]
    ].rename(columns={"open": "night_open", "close": "night_close"})

    # Merge onto master calendar (drops any raw night rows whose dates are not in calendar_dates)
    merged = cal_df.merge(ngt_front, on="date", how="left")
    merged = merged.merge(
        reg_front, left_on="prev_trade_date", right_on="date", how="left", suffixes=("", "_prev_reg")
    ).drop(columns=["date_prev_reg"], errors="ignore")

    # Same-contract join on (prev_trade_date, contract_month)
    reg_lookup = (
        reg_valid[["date", "contract_month", "close"]]
        .drop_duplicates(subset=["date", "contract_month"], keep="last")
        .rename(columns={"date": "prev_trade_date", "close": "prev_same_contract_reg_close"})
    )
    merged = merged.merge(reg_lookup, on=["prev_trade_date", "contract_month"], how="left")

    # Valid night session requires BOTH valid night OHLC AND valid prior same-contract regular close
    has_night = (
        merged["contract_month"].notna()
        & merged["night_close"].notna()
        & (merged["night_close"] > 0)
        & merged["night_open"].notna()
        & (merged["night_open"] > 0)
        & merged["prev_same_contract_reg_close"].notna()
        & (merged["prev_same_contract_reg_close"] > 0)
    )

    # Track last actual active night contract across missing-night days
    active_night_cm = merged["contract_month"].where(has_night, other=pd.NA)
    prev_night_contract = active_night_cm.ffill().shift(1)

    rollover_vs_prev_night = prev_night_contract.notna() & (active_night_cm != prev_night_contract)
    rollover_vs_prev_reg = merged["reg_front_month"].notna() & (active_night_cm != merged["reg_front_month"])
    is_rollover = has_night & (rollover_vs_prev_night | rollover_vs_prev_reg)

    out = pd.DataFrame(index=cal_idx)
    out["tx_night_ret"] = 0.0
    out["tx_night_open_gap"] = 0.0
    out["tx_night_intra_ret"] = 0.0
    out["has_night_session"] = has_night.astype(int).values
    out["is_rollover_night"] = is_rollover.astype(int).values
    out["contract_month"] = active_night_cm.fillna("").values

    valid_mask = has_night.values
    m_valid = merged.loc[valid_mask]
    out.loc[valid_mask, "tx_night_ret"] = (
        m_valid["night_close"].values / m_valid["prev_same_contract_reg_close"].values
    ) - 1.0
    out.loc[valid_mask, "tx_night_open_gap"] = (
        m_valid["night_open"].values / m_valid["prev_same_contract_reg_close"].values
    ) - 1.0
    out.loc[valid_mask, "tx_night_intra_ret"] = (
        m_valid["night_close"].values / m_valid["night_open"].values
    ) - 1.0

    # Available at 08:30 CST on day D
    out["feature_available_at_cst"] = [f"{d:%Y-%m-%d} 08:30:00" for d in out.index]
    return out


# ---------------------------------------------------------------------------
# 4. Synthetic Self-Test (--self-test, Offline)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    print("[SELF-TEST] Running offline verification suite...")
    # Test timeline:
    # - 2024-01-05 (Fri): Regular & Night (202401)
    # - 2024-01-08 (Mon, post-weekend): Missing night session (has_night=0, no ffill); regular trades 202401 & 202402
    # - 2024-01-09 (Tue): Rollover night switches from 202401 -> 202402 AFTER a missing-night day!
    #   202401 prior reg close = 17800, 202402 prior reg close = 17500 (-300 spread trap).
    #   Night 202402 opens 17517.5 (+0.1%), closes 17587.5 (+0.5%).
    # - 2024-01-10 (Wed): Normal 202402 night session; denominator = 2024-01-09 regular 202402 close (17600).
    # - 2024-01-11 (Thu): Night session exists for 202403, but 202403 had NO prior regular close -> graceful 0 fallback.
    rows = [
        # Fri 2024-01-05
        {"date": "2024/01/05", "contract": "TX", "expiry": "202401", "session": "盤後", "open": 17700, "close": 17750, "volume": 40000},
        {"date": "2024/01/05", "contract": "TX", "expiry": "202401", "session": "一般", "open": 17750, "close": 17780, "volume": 90000},
        # Mon 2024-01-08 (Weekend gap; night session missing; regular trades 202401 & 202402)
        {"date": "2024/01/08", "contract": "TX", "expiry": "202401", "session": "一般", "open": 17780, "close": 17800, "volume": 85000},
        {"date": "2024/01/08", "contract": "TX", "expiry": "202402", "session": "一般", "open": 17480, "close": 17500, "volume": 30000},
        # Tue 2024-01-09 (Rollover night to 202402 right after missing-night day 2024-01-08!)
        {"date": "2024/01/09", "contract": "TX", "expiry": "202402", "session": "盤後", "open": 17517.5, "close": 17587.5, "volume": 55000},
        {"date": "2024/01/09", "contract": "TX", "expiry": "202402", "session": "一般", "open": 17590.0, "close": 17600.0, "volume": 95000},
        # Wed 2024-01-10 (Normal 202402 night session)
        {"date": "2024/01/10", "contract": "TX", "expiry": "202402", "session": "盤後", "open": 17600.0, "close": 17776.0, "volume": 50000},
        {"date": "2024/01/10", "contract": "TX", "expiry": "202402", "session": "一般", "open": 17780.0, "close": 17800.0, "volume": 92000},
        # Thu 2024-01-11 (202403 night row without prior regular close -> must degrade safely to has_night=0)
        {"date": "2024/01/11", "contract": "TX", "expiry": "202403", "session": "盤後", "open": 17800.0, "close": 17850.0, "volume": 1000},
        {"date": "2024/01/11", "contract": "TX", "expiry": "202402", "session": "一般", "open": 17800.0, "close": 17820.0, "volume": 90000},
    ]
    csv_buf = io.StringIO()
    pd.DataFrame(rows).rename(
        columns={
            "date": "交易日期",
            "contract": "契約",
            "expiry": "到期月份(週別)",
            "session": "交易時段",
            "open": "開盤價",
            "close": "收盤價",
            "volume": "成交量",
        }
    ).to_csv(csv_buf, index=False)

    parsed = parse_taifex_csv_text(csv_buf.getvalue())
    cal = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11"])
    feats = build_features(parsed, calendar_dates=cal)

    # (a) Date stamp check: night session stamped 2024-01-09 stays on 2024-01-09 (no extra shift)
    d_roll = pd.Timestamp("2024-01-09")
    assert feats.loc[d_roll, "has_night_session"] == 1, "2024-01-09 should have night session"
    assert feats.loc[d_roll, "contract_month"] == "202402", "Rollover night should pick 202402"
    assert feats.loc[d_roll, "is_rollover_night"] == 1, "2024-01-09 must detect rollover even after missing night"

    # (b) Same-contract denominator check: 17587.5 / 17500 - 1 = +0.005 (NOT 17587.5 / 17800 - 1 = -0.0119)
    expected_ret = 17587.5 / 17500.0 - 1.0
    expected_gap = 17517.5 / 17500.0 - 1.0
    assert abs(feats.loc[d_roll, "tx_night_ret"] - expected_ret) < 1e-9, "Rollover return used wrong contract!"
    assert abs(feats.loc[d_roll, "tx_night_open_gap"] - expected_gap) < 1e-9, "Rollover open gap used wrong contract!"

    # (c) Missing night session check (2024-01-08): must fill 0.0, has_night=0, is_rollover=0, NO ffill
    d_miss = pd.Timestamp("2024-01-08")
    assert feats.loc[d_miss, "has_night_session"] == 0, "Missing night must have has_night_session=0"
    assert feats.loc[d_miss, "is_rollover_night"] == 0, "Missing night must have is_rollover_night=0"
    assert feats.loc[d_miss, "tx_night_ret"] == 0.0, "Missing night return must be 0.0 (no ffill)"
    assert feats.loc[d_miss, "tx_night_open_gap"] == 0.0, "Missing night open gap must be 0.0"

    # (d) Post-rollover normal day (2024-01-10) & missing prev_close safeguard (2024-01-11)
    d_norm = pd.Timestamp("2024-01-10")
    assert feats.loc[d_norm, "is_rollover_night"] == 0, "Normal day after rollover must have is_rollover_night=0"
    assert abs(feats.loc[d_norm, "tx_night_ret"] - (17776.0 / 17600.0 - 1.0)) < 1e-9, "Denominator mismatch on 2024-01-10"

    d_no_denom = pd.Timestamp("2024-01-11")
    assert feats.loc[d_no_denom, "has_night_session"] == 0, "Missing prev same-contract close must degrade to has_night=0"
    assert feats.loc[d_no_denom, "tx_night_ret"] == 0.0, "Missing prev same-contract close must fill 0.0"

    print("[SELF-TEST] ALL ASSERTIONS PASSED SUCCESSFULLY.")


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------
def load_calendar_csv(cal_path: Optional[str]) -> Optional[pd.DatetimeIndex]:
    if not cal_path:
        return None
    df = pd.read_csv(cal_path)
    date_col = next((c for c in df.columns if c.lower() in ("date", "tradedate", "交易日期")), df.columns[0])
    return pd.DatetimeIndex(pd.to_datetime(df[date_col]).dt.normalize().unique())


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch TAIFEX TX night features (pre-market 08:30 aligned)")
    parser.add_argument("--start", type=str, default=DEFAULT_START, help="Start date YYYY-MM-DD (default: 2017-05-15)")
    parser.add_argument("--end", type=str, default=dt.date.today().strftime("%Y-%m-%d"), help="End date YYYY-MM-DD")
    parser.add_argument("--calendar", type=str, default=None, help="Optional TAIEX trading calendar CSV path")
    parser.add_argument("--out", type=str, default="data/frozen/tx_night_features.parquet", help="Output .parquet or .csv")
    parser.add_argument("--cache-dir", type=str, default="data/raw/taifex_tx", help="Directory to cache monthly raw CSVs")
    parser.add_argument("--self-test", action="store_true", help="Run offline synthetic verification and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    start_dt = dt.date.fromisoformat(args.start)
    end_dt = dt.date.fromisoformat(args.end)
    cache_path = Path(args.cache_dir)

    frames: List[pd.DataFrame] = []
    for m_start, m_end in iter_month_ranges(start_dt, end_dt):
        csv_text = fetch_month_raw(m_start, m_end, cache_dir=cache_path)
        if csv_text:
            parsed = parse_taifex_csv_text(csv_text)
            if not parsed.empty:
                frames.append(parsed)

    if not frames:
        raise RuntimeError("No valid TAIFEX TX data retrieved. Check network or TAIFEX_DEFAULT_FORM parameters.")

    raw_tx = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["date", "contract", "contract_month", "session"], keep="last"
    )
    cal_idx = load_calendar_csv(args.calendar)
    features = build_features(raw_tx, calendar_dates=cal_idx)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".csv":
        features.to_csv(out_path, index=True)
    else:
        features.to_parquet(out_path, index=True)

    print(
        f"[DONE] Saved {len(features)} rows ({features.index.min().date()} ~ {features.index.max().date()}) "
        f"to {out_path} | night_days={int(features['has_night_session'].sum())}, "
        f"rollover_nights={int(features['is_rollover_night'].sum())}"
    )


if __name__ == "__main__":
    main()