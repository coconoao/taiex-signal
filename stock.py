"""個股／ETF 歷史資料與中長期研究：python stock.py 2330

預設取得可用的 10 年日線資料，提供 1m/3m/6m 的個股專屬研究模型。
歷史財報另列參考，不納入模型特徵，避免把缺乏歷史公告時點的財報欄位誤當成 point-in-time 資料。
"""
import sys
import json

import numpy as np
import pandas as pd


def _hist(yf, sym):
    last_error = None
    for attempt in range(2):
        try:
            # Bound each provider request so a stalled Yahoo response cannot occupy
            # the web worker indefinitely. Retry once for transient failures only.
            raw = yf.Ticker(sym).history(period="10y", auto_adjust=True, timeout=10)
            if raw is not None and not raw.empty and "Close" in raw:
                columns = ["Close"] + (["Volume"] if "Volume" in raw.columns else [])
                frame = raw[columns].dropna(subset=["Close"]).copy()
                frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
                frame = frame[~frame.index.duplicated(keep="last")].sort_index()
                if len(frame):
                    return frame
            last_error = ValueError("Yahoo Finance 回傳空行情")
        except Exception as exc:
            last_error = exc
            # Authentication/permission failures will not recover by retrying.
            if getattr(exc, "code", None) in (401, 403) or "HTTP Error 401" in str(exc) or "HTTP Error 403" in str(exc):
                break
        if attempt < 1:
            import time
            time.sleep(1.5)
    raise RuntimeError(
        f"{sym} 行情下載失敗；可能遇到 Yahoo Finance 限流（HTTP 429）。最後錯誤：{last_error}"
    )


def _hist_finmind(code):
    """Yahoo 失敗或歷史太短時的備援：FinMind TaiwanStockPrice（未還原收盤）。

    7765（2025-09-08 上市，興櫃自 2024-08-20）與 00407A（2026-06-24 上市）
    在 Yahoo .TW 都有資料，但 Render 出口 IP 遇 Yahoo 限流時整檔查詢失敗；
    FinMind 公開額度可回同等長度歷史。未還原價僅作備援並在結果標示來源。
    """
    import datetime as dt
    import urllib.parse
    import urllib.request

    end = dt.date.today()
    start = end - dt.timedelta(days=3653)
    query = urllib.parse.urlencode({
        "dataset": "TaiwanStockPrice", "data_id": code,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
    })
    req = urllib.request.Request(
        "https://api.finmindtrade.com/api/v4/data?" + query,
        headers={"User-Agent": "taiex-signal/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))
    rows = payload.get("data") or []
    if not rows:
        raise RuntimeError(f"FinMind 查無 {code} 行情")
    frame = pd.DataFrame(rows)
    frame.index = pd.to_datetime(frame["date"]).dt.normalize()
    out = pd.DataFrame({
        "Close": pd.to_numeric(frame["close"], errors="coerce"),
        "Volume": pd.to_numeric(frame.get("Trading_Volume"), errors="coerce"),
    }).dropna(subset=["Close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if out.empty:
        raise RuntimeError(f"FinMind {code} 行情為空")
    return out


def fundamentals(t):
    out, info = [], {}
    try:
        info = t.info or {}
    except Exception:
        pass

    def add(item, val, good=None, fmt="{:.1f}%"):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return
        out.append({
            "item": item, "value": fmt.format(val),
            "flag": 0 if good is None else (1 if good else -1)
        })

    try:
        q = t.quarterly_income_stmt
        row = lambda *names: next((q.loc[name].dropna().sort_index() for name in names if name in q.index), None)
        rev = row("Total Revenue", "Operating Revenue")
        ni, gp, op = row("Net Income"), row("Gross Profit"), row("Operating Income")
        if rev is not None and len(rev) >= 5:
            yoy = (rev.iloc[-1] / rev.iloc[-5] - 1) * 100
            add("最近一季營收年增率", yoy, yoy > 0)
            for name, series in (("毛利率", gp), ("營業利益率", op), ("稅後淨利率", ni)):
                if series is not None and len(series) >= 5:
                    now = series.iloc[-1] / rev.iloc[-1] * 100
                    ago = series.iloc[-5] / rev.iloc[-5] * 100
                    add(f"{name}（去年同季 {ago:.1f}%）", now, now > ago)
    except Exception:
        pass

    add("本益比（近四季）", info.get("trailingPE"), None, "{:.1f}")
    add("預估本益比", info.get("forwardPE"), None, "{:.1f}")
    roe = info.get("returnOnEquity")
    add("股東權益報酬率", None if roe is None else roe * 100,
        None if roe is None else roe > 0.08)
    debt_equity = info.get("debtToEquity")
    add("負債／權益", debt_equity,
        None if debt_equity is None else debt_equity < 100)
    return out


def _historical_horizon_summary(close, horizon):
    forward = (close.shift(-horizon) / close - 1).dropna()
    if forward.empty:
        return None
    return {
        "n": int(len(forward)),
        "positive_pct": round(float((forward > 0).mean()) * 100, 1),
        "average_return_pct": round(float(forward.mean()) * 100, 2),
        "median_return_pct": round(float(forward.median()) * 100, 2),
        "p10_pct": round(float(forward.quantile(0.10)) * 100, 2),
        "p90_pct": round(float(forward.quantile(0.90)) * 100, 2),
        "overlapping_windows": True,
    }


def analyze(code):
    import yfinance as yf

    code = str(code or "").strip().upper()
    for suffix in (".TWO", ".TW"):
        if code.endswith(suffix):
            code = code[:-len(suffix)]
            break
    if not code or not code[0].isdigit() or not code.isalnum() or len(code) > 12:
        raise ValueError("請輸入台股代號，例如 2330、0050 或 00679B")

    # 上市 .TW、上櫃 .TWO 都試，保留最長的一份；舊版只要 .TW 回傳 <60 日
    # 就丟棄、.TWO 又失敗時整檔報錯，新上市標的因此跑不出來。
    stock_data = sym = None
    data_source = None
    errors = []
    for suffix in (".TW", ".TWO"):
        try:
            history = _hist(yf, code + suffix)
        except RuntimeError as exc:
            errors.append(str(exc))
            continue
        if stock_data is None or len(history) > len(stock_data):
            stock_data, sym, data_source = history, code + suffix, "Yahoo Finance（還原價）"
        if len(history) >= 60:
            break
    if stock_data is None or len(stock_data) < 60:
        # Yahoo 限流（Render 共用出口 IP 常見）或歷史太短：改 FinMind 備援。
        try:
            fallback = _hist_finmind(code)
            if stock_data is None or len(fallback) > len(stock_data):
                stock_data, sym = fallback, code
                data_source = "FinMind（未還原收盤，Yahoo 備援）"
        except Exception as exc:
            errors.append(f"FinMind 備援失敗：{exc}")
    if stock_data is None or len(stock_data) < 2:
        detail = "；".join(errors)
        raise ValueError(f"找不到 {code} 的歷史行情，請確認代號或稍後重試。{detail}")

    import os
    if os.path.exists("signals.json"):
        try:
            with open("signals.json", encoding="utf-8") as stream:
                if json.load(stream).get("demo"):
                    raise ValueError("目前仍是示範行情，請先更新真實行情與訊號，再使用個股分析。")
        except json.JSONDecodeError:
            raise ValueError("行情資料檔案格式錯誤，請重新更新行情與訊號。")

    px = stock_data["Close"].dropna()
    try:
        mk = _hist(yf, "^TWII")["Close"].dropna()
    except Exception:
        mk = pd.Series(dtype=float)  # 大盤抓不到時 Beta 留空，不整檔失敗
    f5 = px.shift(-5) / px - 1

    def summarize(values):
        values = values.dropna()
        if values.empty:
            return None
        return {
            "n": int(len(values)),
            "win": round(float((values > 0).mean()) * 100, 1),
            "avg": round(float(values.mean()) * 100, 2),
            "p10": round(float(values.quantile(0.1)) * 100, 2),
            "p90": round(float(values.quantile(0.9)) * 100, 2),
        }

    stock_expected = summarize(f5)
    returns = pd.concat(
        [px.pct_change(), mk.pct_change()], axis=1, keys=["s", "m"]
    ).dropna().tail(252)
    # 短歷史（新上市）Beta 留空顯示「資料不足」，不要整檔查詢失敗。
    beta = None
    if len(returns) >= 30:
        market_var = float(returns["m"].var())
        if np.isfinite(market_var) and market_var > 0:
            value = float(returns["s"].cov(returns["m"]) / market_var)
            beta = round(value, 2) if np.isfinite(value) else None

    ticker = yf.Ticker(sym if sym != code else code + ".TW")
    try:
        quote_type = (ticker.info or {}).get("quoteType", "")
    except Exception:
        quote_type = ""
    if str(quote_type).upper() == "ETF" or (sym == code and code.startswith("00")):
        asset_type = "ETF"
    else:
        asset_type = "股票"

    try:
        import stock_model_research
        long_term = stock_model_research.analyze(
            px, mk, stock_data["Volume"] if "Volume" in stock_data else None
        )
    except Exception:
        # 中長期模型跑不出來（歷史太短等）只降級該區塊，基本資料照常回傳。
        long_term = {
            "history_sessions": int(len(px)),
            "horizons": {name: {"status": "insufficient",
                                "note": "歷史樣本不足，中長期機率待累積。"}
                         for name in ("1m", "3m", "6m")},
            "recent_signals": {},
        }
    historical_horizons = {
        "1m": _historical_horizon_summary(px, 21),
        "3m": _historical_horizon_summary(px, 63),
        "6m": _historical_horizon_summary(px, 126),
    }

    return {
        "code": code,
        "symbol": sym,
        "asset_type": asset_type,
        "last": round(float(px.iloc[-1]), 2),
        "asof": str(px.index[-1].date()),
        "history_start": str(px.index[0].date()),
        "history_sessions": int(len(px)),
        "history_years_requested": 10,
        "beta": beta,
        "stock_expected": stock_expected,
        "historical_horizons": historical_horizons,
        "long_term_model": long_term,
        "data_source": data_source,
        "mom20": (round(float(px.iloc[-1] / px.iloc[-21] - 1) * 100, 1)
                  if len(px) >= 21 else None),
        "vol60": (round(float(px.pct_change().tail(60).std() * np.sqrt(252)) * 100, 1)
                  if px.pct_change().tail(60).count() >= 20 else None),
        "fundamentals": [] if asset_type == "ETF" else fundamentals(ticker),
    }


if __name__ == "__main__":
    print(json.dumps(analyze(sys.argv[1]), ensure_ascii=False, indent=1))
