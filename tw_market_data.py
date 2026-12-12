"""Official Taiwan stock-market historical data adapter.

TWSE listed shares: monthly STOCK_DAY endpoint.
TPEx OTC shares: monthly afterTrading/tradingStock endpoint.
TAIEX benchmark: monthly MI_5MINS_HIST endpoint.

The provider returns end-of-day history, not an intraday real-time feed.
"""
from __future__ import annotations

import calendar
import datetime as dt
import json
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from curl_cffi import requests as curl_requests


class MarketDataError(RuntimeError):
    """Market-data failure with a non-sensitive, machine-readable category."""

    def __init__(self, message, diagnostic_code=None):
        super().__init__(message)
        self.diagnostic_code = diagnostic_code


_HEADERS = {
    # Match a normal browser request to the TWSE historical-data page.
    # Some edge nodes treat generic client headers differently.
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
    "Referer": "https://www.twse.com.tw/zh/trading/historical/stock-day.html",
}
_CACHE_LOCK = threading.Lock()
_STOCK_CACHE = {}
_INDEX_CACHE = {}
_CACHE_TTL_SECONDS = 4 * 60 * 60


def _request_json(url: str) -> dict:
    original_host = urllib.parse.urlparse(url).hostname
    request_url = url
    last_error = None
    code = None
    redirect_count = 0
    attempt = 0
    # Exchange rate limiting from a shared egress IP (Render) often surfaces
    # as HTTP 429/5xx, an HTML error page (invalid JSON), or a dropped
    # connection rather than a clean error. One bad month must not fail the
    # whole query (7765), so retry those transient failures with backoff.
    # Auth/other 4xx failures are not retried.
    while attempt < 3:
        try:
            response = curl_requests.get(
                request_url,
                headers=_HEADERS,
                timeout=15,
                impersonate="chrome",
                allow_redirects=False,
            )
            code = response.status_code
            if code == 308:
                # Follow only HTTPS redirects that stay on the original,
                # allowlisted exchange host; never forward requests elsewhere.
                location = response.headers.get("Location")
                target = urllib.parse.urljoin(request_url, location or "")
                target_parts = urllib.parse.urlparse(target)
                if (
                    location
                    and redirect_count < 3
                    and target_parts.scheme == "https"
                    and target_parts.hostname == original_host
                ):
                    request_url = target
                    redirect_count += 1
                    continue
                break
            if code in (401, 403):
                break
            if code == 429 or (code is not None and code >= 500):
                if attempt < 2:
                    attempt += 1
                    print(
                        f"[stock-analysis] official_request retry={attempt} "
                        f"diagnostic=http_{int(code)}",
                        flush=True,
                    )
                    time.sleep(1.5 * attempt)
                    continue
                break
            if code is not None and code >= 400:
                break
            payload = response.content
            parsed = json.loads(payload.decode("utf-8-sig"))
            if not isinstance(parsed, dict):
                raise MarketDataError(
                    "交易所回傳格式不是 JSON 物件",
                    diagnostic_code="provider_invalid_json_shape",
                )
            return parsed
        except MarketDataError:
            raise
        except Exception as exc:
            # Invalid JSON (rate-limit HTML page), timeouts and network
            # errors are transient from a shared egress IP; retry them too.
            last_error = exc
            code = None
            if attempt < 2:
                attempt += 1
                kind = (
                    "invalid_json"
                    if isinstance(exc, json.JSONDecodeError)
                    else "timeout"
                    if "timeout" in type(exc).__name__.lower()
                    else "request_error"
                )
                print(
                    f"[stock-analysis] official_request retry={attempt} "
                    f"diagnostic={kind}",
                    flush=True,
                )
                time.sleep(1.5 * attempt)
                continue
            break

    # Keep diagnostics useful without recording full URLs, query strings, or
    # request payloads. The adapter only calls fixed public exchange hosts.
    host = urllib.parse.urlparse(url).hostname or "unknown-host"
    if host in ("www.twse.com.tw", "twse.com.tw"):
        source = "twse"
    elif host in ("www.tpex.org.tw", "tpex.org.tw"):
        source = "tpex"
    else:
        source = "unknown"

    # Keep the existing human-readable exception for internal handling, while
    # attaching a bounded enum-like diagnostic that cannot contain URL/query
    # data, symbols, response bodies, or exception messages.
    if code is not None:
        diagnostic = f"{source}_http_{int(code)}"
        detail = f"HTTPError(http={int(code)})"
    elif getattr(last_error, "errno", None) is not None:
        errno = int(last_error.errno)
        diagnostic = f"{source}_network_errno_{errno}"
        detail = f"{type(last_error).__name__}(errno={errno})"
    elif isinstance(last_error, TimeoutError) or "timeout" in type(last_error).__name__.lower():
        diagnostic = f"{source}_timeout"
        detail = f"{type(last_error).__name__}/timeout"
    elif isinstance(last_error, json.JSONDecodeError):
        diagnostic = f"{source}_invalid_json"
        detail = "JSONDecodeError"
    else:
        diagnostic = f"{source}_request_error"
        detail = type(last_error).__name__ if last_error is not None else "HTTPError"
    raise MarketDataError(
        f"官方行情來源連線失敗：{host} {detail}",
        diagnostic_code=diagnostic,
    )


def _fugle_timestamp(value):
    """Parse Fugle epoch timestamps (seconds, milliseconds, or microseconds)."""
    if value is None:
        return None
    try:
        stamp = float(value)
        if stamp > 1e14:
            stamp /= 1_000_000
        elif stamp > 1e11:
            stamp /= 1_000
        return dt.datetime.fromtimestamp(stamp, tz=dt.timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def load_intraday_quote(code: str):
    """Fetch one on-demand Fugle quote; never substitute historical close as realtime."""
    import os
    from zoneinfo import ZoneInfo

    api_key = os.environ.get("FUGLE_API_KEY", "").strip()
    if not api_key:
        return {"available": False, "realtime": False, "status": "NO_API_KEY"}

    symbol = str(code).strip().upper()
    if not symbol or not symbol[0].isdigit() or not symbol.isalnum() or len(symbol) > 12:
        return {"available": False, "realtime": False, "status": "INVALID_SYMBOL"}

    url = (
        "https://api.fugle.tw/marketdata/v1.0/stock/intraday/quote/"
        + urllib.parse.quote(symbol, safe="")
    )
    try:
        response = curl_requests.get(
            url,
            headers={"X-API-KEY": api_key, "Accept": "application/json"},
            timeout=8,
            impersonate="chrome",
        )
        status_code = response.status_code
        if status_code in (401, 403):
            return {"available": False, "realtime": False, "status": "AUTH_FAILED"}
        if status_code == 429:
            return {"available": False, "realtime": False, "status": "RATE_LIMITED"}
        if status_code != 200:
            return {"available": False, "realtime": False, "status": "PROVIDER_ERROR"}

        payload = json.loads(response.content.decode("utf-8-sig"))
        if not isinstance(payload, dict) or str(payload.get("symbol", "")).upper() != symbol:
            return {"available": False, "realtime": False, "status": "INVALID_DATA"}

        price = _number(payload.get("lastPrice"))
        if price is None or price <= 0:
            price = _number(payload.get("closePrice"))
        if price is None or price <= 0:
            last_trade = payload.get("lastTrade") or {}
            price = _number(last_trade.get("price")) if isinstance(last_trade, dict) else None
        if price is None or price <= 0:
            return {"available": False, "realtime": False, "status": "NO_TRADE_DATA"}

        last_trade = payload.get("lastTrade") or {}
        trade_time = _fugle_timestamp(
            last_trade.get("time") if isinstance(last_trade, dict) else None
        ) or _fugle_timestamp(payload.get("closeTime"))
        updated_time = _fugle_timestamp(payload.get("lastUpdated")) or trade_time
        if updated_time is None:
            return {"available": False, "realtime": False, "status": "INVALID_TIMESTAMP"}

        now = dt.datetime.now(dt.timezone.utc)
        age_seconds = (now - updated_time).total_seconds()
        local_today = now.astimezone(ZoneInfo("Asia/Taipei")).date().isoformat()
        quote_date = str(payload.get("date") or "")
        realtime = (
            quote_date == local_today
            and -30 <= age_seconds <= 300
        )
        return {
            "available": True,
            "realtime": realtime,
            "status": "REALTIME" if realtime else "STALE",
            "symbol": symbol,
            "name": str(payload.get("name") or "")[:40],
            "price": round(float(price), 4),
            "change": _number(payload.get("change")),
            "change_percent": _number(payload.get("changePercent")),
            "volume": _number((payload.get("total") or {}).get("tradeVolume"))
            if isinstance(payload.get("total"), dict) else None,
            "exchange": str(payload.get("exchange") or "")[:12],
            "market": str(payload.get("market") or "")[:12],
            "date": quote_date,
            "trade_time": trade_time.isoformat() if trade_time else None,
            "updated_at": updated_time.isoformat(),
            "age_seconds": max(0, round(age_seconds)),
            "is_trial": bool(payload.get("isTrial", False)),
        }
    except Exception as exc:
        # Never log or return exception text: it may contain request details.
        status = "TIMEOUT" if "timeout" in type(exc).__name__.lower() else "PROVIDER_ERROR"
        return {"available": False, "realtime": False, "status": status}

def _month_starts(years: int = 10):
    today = dt.date.today()
    start = dt.date(today.year - years, today.month, 1)
    current = dt.date(start.year, start.month, 1)
    end = dt.date(today.year, today.month, 1)
    values = []
    while current <= end:
        values.append(current)
        year, month = current.year, current.month + 1
        current = dt.date(year + (month == 13), 1 if month == 13 else month, 1)
    return values


def _roc_date(value: str) -> dt.date:
    raw = str(value or "").strip().replace("*", "").replace("＊", "")
    raw = raw.replace("年", "/").replace("月", "/").replace("日", "")
    parts = raw.split("/")
    if len(parts) != 3:
        raise ValueError("日期格式錯誤")
    year, month, day = (int(part) for part in parts)
    if year < 1911:
        year += 1911
    return dt.date(year, month, day)


def _number(value):
    raw = str(value if value is not None else "").strip()
    raw = raw.replace(",", "").replace("＋", "+").replace("－", "-")
    if raw in ("", "--", "—", "-", "X", "x"):
        return None
    # X-prefixed exchange values (for example X0.00) indicate a non-comparable
    # reference-price day; they are not a numeric zero change.
    if raw.startswith(("X", "x")):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _twse_month(code: str, month: dt.date):
    params = urllib.parse.urlencode({
        "date": month.strftime("%Y%m01"),
        "stockNo": code,
        "response": "json",
    })
    url = "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY?" + params
    payload = _request_json(url)
    status = payload.get("stat")
    if status == "很抱歉，沒有符合條件的資料!":
        return []
    if status != "OK":
        raise MarketDataError(
            f"TWSE STOCK_DAY 回傳非成功狀態：{status or 'missing stat'}",
            diagnostic_code="twse_provider_status",
        )
    rows = []
    for item in payload.get("data") or []:
        if len(item) < 8:
            continue
        try:
            day = _roc_date(item[0])
            volume = _number(item[1])
            open_price, high, low, close = (_number(x) for x in item[3:7])
            change = _number(item[7])
            if close is None or volume is None:
                continue
            rows.append({
                "date": day, "open": open_price, "high": high, "low": low,
                "raw_close": close, "change": change, "volume": volume,
            })
        except (ValueError, TypeError):
            continue
    return rows


def _tpex_month(code: str, month: dt.date):
    params = urllib.parse.urlencode({
        "code": code,
        "date": month.strftime("%Y/%m/01"),
        "id": "",
        "response": "json",
    })
    url = "https://www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock?" + params
    payload = _request_json(url)
    tables = payload.get("tables") or []
    if not tables:
        return []
    rows = []
    for item in tables[0].get("data") or []:
        if len(item) < 8:
            continue
        try:
            day = _roc_date(item[0])
            lots = _number(item[1])
            open_price, high, low, close = (_number(x) for x in item[3:7])
            change = _number(item[7])
            if close is None or lots is None:
                continue
            rows.append({
                "date": day, "open": open_price, "high": high, "low": low,
                "raw_close": close, "change": change, "volume": lots * 1000.0,
            })
        except (ValueError, TypeError):
            continue
    return rows


def _twse_exright_month(month: dt.date):
    params = urllib.parse.urlencode({
        "startDate": month.strftime("%Y%m01"),
        "endDate": (dt.date(month.year, month.month, calendar.monthrange(month.year, month.month)[1])).strftime("%Y%m%d"),
        "response": "json",
    })
    url = "https://www.twse.com.tw/rwd/zh/exRight/TWT49U?" + params
    payload = _request_json(url)
    fields = payload.get("fields") or []
    rows = payload.get("data") or []
    if not fields:
        return {}
    positions = {name: index for index, name in enumerate(fields)}
    required = ("資料日期", "股票代號", "除權息參考價", "權/息")
    if any(name not in positions for name in required):
        raise MarketDataError("TWSE 除權息資料欄位格式不符", diagnostic_code="provider_invalid_json_shape")
    result = {}
    for item in rows:
        try:
            day_text = str(item[positions["資料日期"]]).replace("年", "/").replace("月", "/").replace("日", "")
            day = _roc_date(day_text)
            symbol = str(item[positions["股票代號"]]).strip()
            kind = str(item[positions["權/息"]]).strip()
            reference = _number(item[positions["除權息參考價"]])
            # Only cash-dividend-only rows are used as a fallback. Rights,
            # stock dividends and capital-increase cases require their own
            # verified share/price adjustment factors.
            if symbol and kind in ("息", "除息") and reference and reference > 0:
                result[(symbol, day)] = reference
        except (ValueError, TypeError, IndexError):
            continue
    return result


def _tpex_exright_month(month: dt.date):
    last_day = calendar.monthrange(month.year, month.month)[1]
    params = urllib.parse.urlencode({
        "startDate": month.strftime("%Y/%m/01"),
        "endDate": month.strftime(f"%Y/%m/{last_day:02d}"),
        "response": "json",
    })
    url = "https://www.tpex.org.tw/www/zh-tw/bulletin/exDailyQ?" + params
    payload = _request_json(url)
    result = {}
    for table in payload.get("tables") or []:
        fields = table.get("fields") or []
        rows = table.get("data") or []
        positions = {name: index for index, name in enumerate(fields)}
        required = ("除權息日期", "代號", "除權息參考價", "權/息")
        if any(name not in positions for name in required):
            continue
        for item in rows:
            try:
                day = _roc_date(item[positions["除權息日期"]])
                symbol = str(item[positions["代號"]]).strip()
                kind = str(item[positions["權/息"]]).strip()
                reference = _number(item[positions["除權息參考價"]])
                if symbol and kind in ("息", "除息") and reference and reference > 0:
                    result[(symbol, day)] = reference
            except (ValueError, TypeError, IndexError):
                continue
    return result


def _official_cash_dividend_references(code: str, source: str, rows):
    missing = sorted({
        row["date"].replace(day=1)
        for row in rows
        if row.get("change") is None
    })
    if not missing:
        return {}
    fetcher = _twse_exright_month if source == "TWSE" else _tpex_exright_month
    references = {}
    for month in missing:
        references.update(fetcher(month))
    return {
        day: price
        for (symbol, day), price in references.items()
        if symbol == str(code).strip().upper()
    }


def _fetch_months(fetcher, code: str, months):
    """Fetch monthly history newest-first in small chunks.

    New listings (e.g. 7765, listed 2025-09) previously required probing
    every month back to the start of the 4-year window; pre-listing months
    occasionally return invalid JSON / provider errors and one bad month
    failed the whole query, and 49 requests from a shared egress IP invite
    exchange rate limiting. Fetching newest-first and stopping after a
    fully-empty chunk (listing start reached) avoids both. Errors are
    tolerated only for months strictly before the earliest collected data
    (pre-listing); a failed month inside/after the data range still fails
    closed so incomplete data never enters the model silently.
    """
    collected = []
    errors = []  # (month, exc)
    ordered = sorted(months, reverse=True)
    chunk_size = 6
    for start in range(0, len(ordered), chunk_size):
        chunk = ordered[start:start + chunk_size]
        chunk_rows = 0
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(fetcher, code, month): month for month in chunk}
            for future in as_completed(futures):
                month = futures[future]
                try:
                    rows = future.result()
                    chunk_rows += len(rows)
                    collected.extend(rows)
                except Exception as exc:
                    errors.append((month, exc))
        if collected and chunk_rows == 0:
            # Reached months before listing; older months cannot add data.
            break
    if collected:
        earliest = min(row["date"] for row in collected).replace(day=1)
        fatal = [(m, e) for m, e in errors if m >= earliest]
    else:
        fatal = errors
    if fatal and collected:
        # Parallel fetching can trip exchange rate limiting; retry the
        # failed in-range months once, sequentially and slowly, before
        # giving up on the official source entirely.
        still_fatal = []
        for month, _exc in fatal:
            time.sleep(2.0)
            try:
                collected.extend(fetcher(code, month))
                print(
                    "[stock-analysis] stage=stock_history_download "
                    "month_retry status=ok",
                    flush=True,
                )
            except Exception as retry_exc:
                still_fatal.append((month, retry_exc))
        fatal = still_fatal
    if fatal:
        diagnostic_codes = []
        for _month, exc in fatal:
            diagnostic_code = getattr(exc, "diagnostic_code", None)
            diagnostic_codes.append(
                diagnostic_code
                if isinstance(diagnostic_code, str)
                and diagnostic_code.replace("_", "").isalnum()
                else "provider_error"
            )
        safe_codes = ",".join(dict.fromkeys(diagnostic_codes))[:160]
        raise MarketDataError(
            "官方歷史行情有月份下載失敗，為避免不完整資料進入模型，已停止分析：" + str(fatal[0][1]),
            diagnostic_code="history_fetch_failed:" + safe_codes,
        )
    if errors:
        print(
            "[stock-analysis] stage=stock_history_download "
            f"pre_listing_month_errors={len(errors)} tolerated",
            flush=True,
        )
    collected.sort(key=lambda row: row["date"])
    deduped = {}
    for row in collected:
        deduped[row["date"]] = row
    return [deduped[key] for key in sorted(deduped)]


def _identify_exchange(code: str, hint: str | None, months):
    candidates = [("TWSE", _twse_month), ("TPEX", _tpex_month)]
    if hint == "TPEX":
        candidates.reverse()
    # Exchange identification is a quick liveness probe, not a history scan.
    # One latest month per provider keeps an unavailable endpoint from
    # multiplying socket timeouts before the full-history stage begins.
    probe_months = months[-1:]
    probe_failures = []
    for name, fetcher in candidates:
        for month in reversed(probe_months):
            try:
                if fetcher(code, month):
                    return name, fetcher
            except Exception as exc:
                category = getattr(exc, "diagnostic_code", None)
                if not isinstance(category, str) or not category.replace("_", "").isalnum():
                    category = "provider_error"
                probe_failures.append(
                    category if category.startswith(name.lower() + "_")
                    else f"{name.lower()}_{category}"
                )
                # A transport/HTTP failure is unlikely to be month-specific.
                # Stop probing this provider instead of spending another
                # timeout window on adjacent months; still try the other
                # official exchange as a fallback.
                if (
                    category.endswith("_timeout")
                    or "_network_errno_" in category
                    or "_http_" in category
                ):
                    break
                continue
    if probe_failures:
        diagnostic = "exchange_probe_failed:" + ",".join(dict.fromkeys(probe_failures))[:160]
    else:
        diagnostic = "no_recent_history"
    raise MarketDataError(
        f"官方交易所查無 {code} 的近期歷史行情",
        diagnostic_code=diagnostic,
    )


def _to_adjusted_frame(rows, source: str, code: str | None = None, corporate_action_references=None):
    if not rows:
        raise MarketDataError("官方交易所沒有回傳可用的日線資料", diagnostic_code="no_recent_history")
    rows = sorted(rows, key=lambda row: row["date"])
    adjusted = []
    previous_adjusted = None
    corporate_action_references = corporate_action_references or {}
    for row in rows:
        raw_close = float(row["raw_close"])
        change = row["change"]
        if previous_adjusted is None:
            adjusted_close = raw_close
        else:
            if change is None:
                reference_close = corporate_action_references.get(row["date"])
                if reference_close is None:
                    raise MarketDataError(
                        f"{row['date']} 的官方漲跌價差無法解析，且沒有可核對的現金除息參考價，停止使用這批資料",
                        diagnostic_code="provider_error",
                    )
            else:
                reference_close = raw_close - float(change)
            if reference_close <= 0:
                raise MarketDataError(f"{row['date']} 的調整參考價不合理", diagnostic_code="provider_error")
            adjusted_close = previous_adjusted * raw_close / reference_close
        adjusted.append({
            "Date": pd.Timestamp(row["date"]),
            "Close": adjusted_close,
            "RawClose": raw_close,
            "Volume": float(row["volume"]),
            "Open": row["open"],
            "High": row["high"],
            "Low": row["low"],
        })
        previous_adjusted = adjusted_close
    frame = pd.DataFrame(adjusted).set_index("Date").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame.attrs["source"] = source
    frame.attrs["price_basis"] = "official_reference_price_chained_adjusted"
    return frame


def _load_finmind_history(code: str, years: int = 10):
    """FinMind TaiwanStockPrice fallback (unadjusted close).

    No-token public quota is per-IP; shared egress IPs (e.g. Render) can
    exhaust it (HTTP 402), so failures carry structured diagnostic codes
    (finmind_http_402 etc.) instead of an opaque message. Set
    FINMIND_TOKEN in the worker environment to use a personal quota.
    """
    import os
    import urllib.error
    end = dt.date.today()
    start = end - dt.timedelta(days=365 * max(years, 1) + 30)
    params = {
        "dataset": "TaiwanStockPrice", "data_id": code,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
    }
    token = os.environ.get("FINMIND_TOKEN", "").strip()
    if token:
        params["token"] = token
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(
        "https://api.finmindtrade.com/api/v4/data?" + query,
        headers={"User-Agent": "taiex-signal/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise MarketDataError(
            f"FinMind HTTP {exc.code}", diagnostic_code=f"finmind_http_{exc.code}"
        ) from exc
    except Exception as exc:
        kind = "timeout" if "timeout" in type(exc).__name__.lower() else "request_error"
        raise MarketDataError(
            f"FinMind 連線失敗：{type(exc).__name__}",
            diagnostic_code=f"finmind_{kind}",
        ) from exc
    rows = payload.get("data") or []
    if not rows:
        msg = str(payload.get("msg") or "")
        code_name = "finmind_quota" if ("402" in msg or "quota" in msg.lower()
                                      or "limit" in msg.lower()) else "finmind_no_data"
        raise MarketDataError(f"FinMind 查無 {code} 行情", diagnostic_code=code_name)
    raw = pd.DataFrame(rows)
    index = pd.to_datetime(raw["date"]).dt.normalize()
    close = pd.to_numeric(raw["close"], errors="coerce")
    frame = pd.DataFrame({
        "Close": close,
        "RawClose": close,
        "Volume": pd.to_numeric(raw.get("Trading_Volume"), errors="coerce"),
        "Open": pd.to_numeric(raw.get("open"), errors="coerce"),
        "High": pd.to_numeric(raw.get("max"), errors="coerce"),
        "Low": pd.to_numeric(raw.get("min"), errors="coerce"),
    })
    frame.index = index
    frame = frame.dropna(subset=["Close"])
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame[frame["Close"] > 0]
    if frame.empty:
        raise MarketDataError(f"FinMind {code} 行情為空", diagnostic_code="finmind_no_data")
    frame.attrs["source"] = "FinMind (unadjusted close, official-source fallback)"
    frame.attrs["price_basis"] = "finmind_unadjusted_close"
    return frame


def _frame_from_rows(rows, source, price_basis):
    frame = pd.DataFrame(rows)
    frame.index = pd.to_datetime(frame.pop("date")).dt.normalize()
    frame = frame.dropna(subset=["Close"])
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame[frame["Close"] > 0]
    if frame.empty:
        raise MarketDataError("備援行情為空", diagnostic_code="fallback_no_data")
    frame.attrs["source"] = source
    frame.attrs["price_basis"] = price_basis
    return frame


def _load_fugle_history(code: str, years: int = 10):
    """Fugle historical candles fallback (key already used for intraday).

    Range per query must be < 1 year, so chunk by year newest-first and
    stop when a chunk returns no data (listing start).
    """
    import os
    api_key = os.environ.get("FUGLE_API_KEY", "").strip()
    if not api_key:
        raise MarketDataError("Fugle API Key 未設定", diagnostic_code="fugle_no_key")
    end = dt.date.today()
    rows = []
    for offset in range(max(years, 1)):
        chunk_end = end - dt.timedelta(days=364 * offset)
        chunk_start = chunk_end - dt.timedelta(days=363)
        query = urllib.parse.urlencode({
            "from": chunk_start.isoformat(), "to": chunk_end.isoformat(),
            "fields": "open,high,low,close,volume",
        })
        url = ("https://api.fugle.tw/marketdata/v1.0/stock/historical/candles/"
               + urllib.parse.quote(code, safe="") + "?" + query)
        response = None
        for attempt in range(3):
            try:
                response = curl_requests.get(
                    url, headers={"X-API-KEY": api_key, "Accept": "application/json"},
                    timeout=15, impersonate="chrome",
                )
            except Exception as exc:
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                kind = "timeout" if "timeout" in type(exc).__name__.lower() else "request_error"
                raise MarketDataError("Fugle 歷史行情連線失敗",
                                      diagnostic_code=f"fugle_{kind}") from exc
            if response.status_code in (429,) or response.status_code >= 500:
                if attempt < 2:
                    print(f"[stock-analysis] fugle_history retry={attempt + 1} "
                          f"diagnostic=fugle_http_{response.status_code}", flush=True)
                    time.sleep(1.5 * (attempt + 1))
                    continue
            break
        if response.status_code != 200:
            raise MarketDataError(f"Fugle HTTP {response.status_code}",
                                  diagnostic_code=f"fugle_http_{response.status_code}")
        payload = json.loads(response.content.decode("utf-8-sig"))
        data = payload.get("data") or []
        if not data:
            break
        for item in data:
            close = _number(item.get("close"))
            if close is None or not item.get("date"):
                continue
            rows.append({
                "date": item["date"], "Close": close, "RawClose": close,
                "Volume": _number(item.get("volume")),
                "Open": _number(item.get("open")), "High": _number(item.get("high")),
                "Low": _number(item.get("low")),
            })
    if not rows:
        raise MarketDataError(f"Fugle 查無 {code} 歷史行情",
                              diagnostic_code="fugle_no_data")
    return _frame_from_rows(
        rows, "Fugle historical (unadjusted close, fallback)",
        "fugle_unadjusted_close")


def _load_yahoo_history(code: str, years: int = 10):
    """Yahoo chart API last-resort fallback (.TW then .TWO, adjusted close).

    code="^TWII" fetches the TAIEX index itself (benchmark fallback).
    """
    last_code = "yahoo_no_data"
    symbols = [code] if code.startswith("^") else [code + ".TW", code + ".TWO"]
    for symbol in symbols:
        response = None
        for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
            url = (f"https://{host}/v8/finance/chart/"
                   + urllib.parse.quote(symbol, safe="")
                   + f"?range={max(years, 1)}y&interval=1d&events=div,splits")
            try:
                response = curl_requests.get(
                    url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
                    timeout=15, impersonate="chrome",
                )
            except Exception:
                last_code = "yahoo_request_error"
                response = None
                continue
            if response.status_code != 200:
                last_code = f"yahoo_http_{response.status_code}"
                response = None
                continue
            break
        if response is None:
            continue
        try:
            result = (json.loads(response.content.decode("utf-8-sig"))
                      ["chart"]["result"][0])
            stamps = result["timestamp"]
            quote = result["indicators"]["quote"][0]
            adj = (result["indicators"].get("adjclose") or [{}])[0].get("adjclose")
        except Exception:
            last_code = "yahoo_invalid_shape"
            continue
        rows = []
        for i, stamp in enumerate(stamps):
            close = quote["close"][i] if i < len(quote.get("close") or []) else None
            if close is None:
                continue
            adjusted = adj[i] if adj and i < len(adj) and adj[i] else close
            rows.append({
                "date": dt.datetime.fromtimestamp(
                    stamp, tz=dt.timezone(dt.timedelta(hours=8))).date().isoformat(),
                "Close": float(adjusted), "RawClose": float(close),
                "Volume": quote["volume"][i] if i < len(quote.get("volume") or []) else None,
                "Open": quote["open"][i] if i < len(quote.get("open") or []) else None,
                "High": quote["high"][i] if i < len(quote.get("high") or []) else None,
                "Low": quote["low"][i] if i < len(quote.get("low") or []) else None,
            })
        if rows:
            return _frame_from_rows(
                rows, "Yahoo Finance (adjusted close, fallback)",
                "yahoo_adjusted_close")
    raise MarketDataError(f"Yahoo 查無 {code} 行情", diagnostic_code=last_code)


def _fallback_history(code: str, years: int):
    """Try Fugle -> FinMind -> Yahoo; aggregate safe diagnostic codes.

    Fugle is key-authenticated (per-key quota, verified 2026-12-12 free
    plan historical candles for 7765/2330/IX0001 return 200), while
    FinMind no-token and Yahoo quotas are per-IP and exhaust quickly on
    Render's shared egress IP (402/429). Fugle first avoids burning the
    query on sources that are already rate-limited.
    """
    codes = []
    for loader in (_load_fugle_history, _load_finmind_history, _load_yahoo_history):
        try:
            return loader(code, years=years)
        except Exception as exc:
            diag = getattr(exc, "diagnostic_code", None)
            codes.append(diag if isinstance(diag, str)
                         and diag.replace("_", "").isalnum() else "provider_error")
            print(f"[stock-analysis] fallback={loader.__name__} status=failed "
                  f"diagnostic={codes[-1]}", flush=True)
    raise MarketDataError(
        "所有備援行情來源皆失敗：" + ",".join(codes),
        diagnostic_code="history_fetch_failed:" + ",".join(codes)[:160],
    )


def _load_stock_history_official(code: str, exchange_hint: str | None = None, years: int = 10):
    code = str(code).strip().upper()
    cache_key = (code, exchange_hint, years)
    now = time.time()
    with _CACHE_LOCK:
        cached = _STOCK_CACHE.get(cache_key)
        if cached and now - cached[0] < _CACHE_TTL_SECONDS:
            return cached[1].copy()

    months = _month_starts(years)

    stage_started = time.perf_counter()
    try:
        source, fetcher = _identify_exchange(code, exchange_hint, months)
    except Exception as exc:
        print(
            "[stock-analysis] stage=exchange_probe status=failed "
            f"elapsed_ms={round((time.perf_counter() - stage_started) * 1000)} "
            f"error_class={type(exc).__name__}",
            flush=True,
        )
        raise
    print(
        "[stock-analysis] stage=exchange_probe status=ok "
        f"elapsed_ms={round((time.perf_counter() - stage_started) * 1000)}",
        flush=True,
    )

    stage_started = time.perf_counter()
    try:
        rows = _fetch_months(fetcher, code, months)
    except Exception as exc:
        print(
            "[stock-analysis] stage=stock_history_download status=failed "
            f"elapsed_ms={round((time.perf_counter() - stage_started) * 1000)} "
            f"error_class={type(exc).__name__}",
            flush=True,
        )
        raise
    print(
        "[stock-analysis] stage=stock_history_download status=ok "
        f"elapsed_ms={round((time.perf_counter() - stage_started) * 1000)}",
        flush=True,
    )
    references = _official_cash_dividend_references(code, source, rows)
    frame = _to_adjusted_frame(rows, source, code, references)
    if len(frame) < 60:
        raise MarketDataError(f"{code} 的官方歷史資料不足 60 個交易日", diagnostic_code="insufficient_history")
    with _CACHE_LOCK:
        _STOCK_CACHE[cache_key] = (now, frame.copy())
    return frame



def load_stock_history(code: str, exchange_hint: str | None = None, years: int = 10):
    """Official history first; FinMind fallback on failure/short history."""
    try:
        return _load_stock_history_official(code, exchange_hint, years=years)
    except Exception as official_exc:
        official_diag = getattr(official_exc, "diagnostic_code", None)
        print(f"[stock-analysis] stage=stock_history official_failed "
              f"diagnostic={official_diag}", flush=True)
        try:
            frame = _fallback_history(str(code).strip().upper(), years)
        except Exception as fallback_exc:
            raise MarketDataError(
                f"{code} 官方歷史資料取得失敗（{official_exc}）；"
                f"備援亦失敗（{fallback_exc}）",
                diagnostic_code=getattr(fallback_exc, "diagnostic_code", None)
                or "history_fetch_failed:official_and_finmind",
            ) from fallback_exc
        if len(frame) < 30:
            raise MarketDataError(
                f"{code} 歷史資料不足 30 個交易日（{len(frame)} 日），暫時無法分析",
                diagnostic_code="insufficient_history",
            )
        cache_key = (str(code).strip().upper(), exchange_hint, years)
        with _CACHE_LOCK:
            _STOCK_CACHE[cache_key] = (time.time(), frame.copy())
        return frame


def _taiex_month(month: dt.date):
    params = urllib.parse.urlencode({
        "date": month.strftime("%Y%m01"),
        "response": "json",
    })
    url = "https://www.twse.com.tw/indicesReport/MI_5MINS_HIST?" + params
    payload = _request_json(url)
    rows = []
    for item in payload.get("data") or []:
        if len(item) < 5:
            continue
        try:
            day = _roc_date(item[0])
            close = _number(item[4])
            if close is not None:
                rows.append((day, close))
        except (ValueError, TypeError):
            continue
    return rows


def _load_taiex_history_official(years: int = 10):
    global _INDEX_CACHE
    now = time.time()
    with _CACHE_LOCK:
        cached = _INDEX_CACHE.get(years)
        if cached and now - cached[0] < _CACHE_TTL_SECONDS:
            return cached[1].copy()

    months = _month_starts(years)
    records = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_taiex_month, month) for month in months]
        errors = []
        for future in as_completed(futures):
            try:
                records.extend(future.result())
            except Exception as exc:
                errors.append(exc)
    if errors:
        diagnostic_codes = []
        for exc in errors:
            diagnostic_code = getattr(exc, "diagnostic_code", None)
            diagnostic_codes.append(
                diagnostic_code
                if isinstance(diagnostic_code, str)
                and diagnostic_code.replace("_", "").isalnum()
                else "provider_error"
            )
        safe_codes = ",".join(dict.fromkeys(diagnostic_codes))[:160]
        raise MarketDataError(
            "官方加權指數歷史資料有月份下載失敗，為避免基準資料不完整，已停止分析：" + str(errors[0]),
            diagnostic_code="history_fetch_failed:" + safe_codes,
        )
    if not records:
        raise MarketDataError(
            "無法取得官方加權指數歷史資料",
            diagnostic_code="twse_provider_error",
        )
    by_date = {}
    for day, close in records:
        by_date[day] = close
    series = pd.Series(
        [by_date[key] for key in sorted(by_date)],
        index=pd.DatetimeIndex(sorted(by_date)),
        name="TAIEX",
        dtype=float,
    )
    if len(series) < 252:
        raise MarketDataError(
            "官方加權指數歷史資料不足 252 個交易日",
            diagnostic_code="twse_provider_error",
        )
    with _CACHE_LOCK:
        _INDEX_CACHE[years] = (now, series.copy())
    return series



def load_taiex_history(years: int = 10):
    """TAIEX benchmark: Fugle IX0001 first, then official/FinMind/Yahoo.

    The official benchmark needs ~49 monthly requests, which trips
    exchange rate limiting on Render's shared egress IP and previously
    killed the whole stock analysis (7765) even when the stock history
    itself had loaded. Fugle historical candles for IX0001 need one
    key-authenticated request per year (verified 200 on the free plan).
    """
    global _INDEX_CACHE
    now = time.time()
    with _CACHE_LOCK:
        cached = _INDEX_CACHE.get(years)
        if cached and now - cached[0] < _CACHE_TTL_SECONDS:
            return cached[1].copy()
    codes = []
    attempts = (
        ("fugle_ix0001", lambda: _load_fugle_history("IX0001", years=years)["Close"]),
        ("official", lambda: _load_taiex_history_official(years=years)),
        ("finmind_taiex", lambda: _load_finmind_history("TAIEX", years=years)["Close"]),
        ("yahoo_twii", lambda: _load_yahoo_history("^TWII", years=years)["Close"]),
    )
    for name, loader in attempts:
        try:
            series = loader().rename("TAIEX").dropna().sort_index()
            series = series[~series.index.duplicated(keep="last")]
            if len(series) < 252:
                raise MarketDataError(
                    "加權指數歷史資料不足 252 個交易日",
                    diagnostic_code="insufficient_history")
            with _CACHE_LOCK:
                _INDEX_CACHE[years] = (time.time(), series.copy())
            print(f"[stock-analysis] taiex_history source={name} "
                  f"sessions={len(series)}", flush=True)
            return series
        except Exception as exc:
            diag = getattr(exc, "diagnostic_code", None)
            codes.append(diag if isinstance(diag, str) else "provider_error")
            print(f"[stock-analysis] taiex_fallback={name} "
                  f"status=failed diagnostic={codes[-1]}", flush=True)
    raise MarketDataError(
        "加權指數歷史資料取得失敗（" + ",".join(codes) + "）",
        diagnostic_code="history_fetch_failed:" + ",".join(codes)[:160],
    )
