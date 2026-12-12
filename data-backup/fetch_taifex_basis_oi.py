#!/usr/bin/env python3
"""資料備援 B：TAIFEX 期貨基差 + 選擇權 OI/PC ratio + 法人淨 OI + 融資 proxy。

來源（皆公開、無密鑰）：
  - TAIFEX futDataDown        TX 日盤/盤後行情（近月收盤/結算/未平倉量）
  - TAIFEX pcRatioDown        TXO 買/賣權成交量、未平倉量、PC ratio（彙總，
                              不抓 optDataDown 逐履約價原始檔：約 3MB/5 日）
  - TAIFEX futContractsDateDown (commodityId=TXF) / optContractsDateDown (TXO)
                              三大法人淨未平倉。**端點限制（2026-12-12 實測）：
                              查詢起日不得早於約 3 年前**，且單次區間 <= ~1 個月。
  - FinMind TaiwanFutures/OptionInstitutionalInvestors（公開、無 token，
    本專案 e1_run/fetch_data.py 已用）補法人淨 OI 的 3 年以前歷史，
    與 TAIFEX 重疊段交叉核對後以 TAIFEX 為主、FinMind 補缺。
  - TWSE FMTQIK（市場成交資訊，月檔）TAIEX 官方收盤 + 成交金額（基差現貨端）。
  - 融資：沿用既有 e1_run/data/margin.csv（FinMind
    TaiwanStockTotalMarginPurchaseShortSale，2013- 起），不重抓逐日 MI_MARGN。
    **整體融資維持率：TWSE 無穩定官方歷史序列可回補**（歷來僅偶發新聞稿
    揭露；2026-09 起臺股儀表板才有當期數字，無歷史回補端點經查證），
    故不建該欄、不用媒體數字回填，改建 proxy（見 manifest）。

防洩漏：每列 date 為資料所屬交易日 D，feature_available_at_cst 一律保守
記 D 21:30（盤後；法人/PC 約 15:00 後、融資晚間公布）。盤前 origin
D+1 08:30 起可用；歷史回補無法存證當時公布時刻，驗證時應另跑
「額外 lag 1 交易日」敏感度（origin 只用截至 D-2）。
衍生欄（chg/dev/turnover 比）皆 trailing 計算，不用未來資料。

快取：raw/taifex/、raw/twse/、raw/finmind/，月/年分段、可重跑增量
（當月/當年檔每次重抓，其餘命中快取跳過；--force 全重抓）。
TX 月檔若 sibling ../tx_night_cache/ 已有同端點同月檔，直接種子複製。
限速：預設每請求間隔 1.0s，失敗指數退避重試 4 次（TAIFEX 偶有
IncompleteRead）。不改正式模型、不寫 Supabase、不碰 holdout。
"""
import argparse, calendar, datetime as dt, io, json, re, shutil, time
from pathlib import Path
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0 (compatible; taiex-signal-research/1.0)"}
TAIFEX = "https://www.taifex.com.tw/cht/3/"
ENDPOINTS = {
    "fut":  (TAIFEX + "futDataDown",
             {"down_type": "1", "commodity_id": "TX", "commodity_id2": "", "market_code": "0"}),
    "pc":   (TAIFEX + "pcRatioDown", {}),
    "futc": (TAIFEX + "futContractsDateDown", {"commodityId": "TXF"}),
    "optc": (TAIFEX + "optContractsDateDown", {"commodityId": "TXO"}),
}
FAILURES = []

def months(start, end):
    cur = dt.date(start.year, start.month, 1)
    while cur <= end:
        last = dt.date(cur.year, cur.month, calendar.monthrange(cur.year, cur.month)[1])
        yield max(cur, start), min(last, end)
        cur = dt.date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)

def decode(raw):
    # utf-8-sig 優先：轉碼 UTF-8 的舊快取不可被 cp950 誤解碼；原始 cp950
    # 位元組過不了 UTF-8 解碼、自動落到 cp950（與
    # fetch_taifex_night_gemini.decode_taifex_bytes 一致，新舊快取可混存）。
    for enc in ("utf-8-sig", "cp950", "big5", "utf-8"):
        try: return raw.decode(enc)
        except UnicodeDecodeError: pass
    return raw.decode("utf-8", errors="replace")

def fetch(url, data=None, params=None, sleep=1.0, tries=4):
    """POST/GET with retries; returns bytes or None. Sleeps after success too."""
    for a in range(tries):
        try:
            r = (requests.post(url, data=data, headers=UA, timeout=60) if data is not None
                 else requests.get(url, params=params, headers=UA, timeout=60))
            if r.status_code == 200 and len(r.content) > 50:
                time.sleep(sleep); return r.content
            print(f"  [retry] {url} status={r.status_code} bytes={len(r.content)}")
        except Exception as e:
            print(f"  [retry] {url} {type(e).__name__}: {e}")
        time.sleep(sleep * (2 ** a))
    return None

def valid_taifex_csv(raw):
    if raw is None: return False
    t = decode(raw)
    return ("alert(" not in t and "<html" not in t.lower()[:200]
            and ("日期" in t.splitlines()[0] if t.splitlines() else False))

def taifex_month(kind, m_start, m_end, raw_dir, sleep, force, seed_dir=None):
    cache = raw_dir / f"{kind}_{m_start:%Y%m}.csv"
    is_current = (m_end >= dt.date.today().replace(day=1))
    if cache.exists() and cache.stat().st_size > 50 and not force and not is_current:
        return decode(cache.read_bytes())
    if kind == "fut" and seed_dir and not force and not is_current:
        # 夜盤管線同端點月檔：tx_YYYYMMDD_YYYYMMDD.csv（整月）
        cands = sorted(seed_dir.glob(f"tx_{m_start:%Y%m}*.csv"))
        for c in cands:
            if valid_taifex_csv(c.read_bytes()):
                shutil.copyfile(c, cache); return decode(cache.read_bytes())
    url, form = ENDPOINTS[kind]
    raw = None
    for attempt in range(4):
        # 查詢迄日落在未來/週末時 TAIFEX 回 alert 錯誤頁 -> 逐日往前縮
        q_end = m_end - dt.timedelta(days=attempt if m_end >= dt.date.today() else 0)
        if q_end < m_start: break
        data = dict(form, queryStartDate=m_start.strftime("%Y/%m/%d"),
                    queryEndDate=q_end.strftime("%Y/%m/%d"))
        raw = fetch(url, data=data, sleep=sleep)
        if valid_taifex_csv(raw): break
        print(f"  [retry-invalid] {kind} {m_start}~{q_end} attempt {attempt+1}")
        time.sleep(5 * (attempt + 1))  # Cloudflare moment / 限流時退避
    if not valid_taifex_csv(raw):
        FAILURES.append(f"{kind} {m_start}~{m_end}: invalid/empty response")
        print(f"  [FAIL] {kind} {m_start}~{m_end}")
        return decode(cache.read_bytes()) if cache.exists() else None
    cache.write_bytes(raw)
    return decode(raw)

def parse_csv(text):
    if not text: return pd.DataFrame()
    lines = text.splitlines()  # TAIFEX 尾逗號 bug：資料列多一欄時剝尾逗號
    if len(lines) > 1:
        n = lines[0].count(",")
        lines = [lines[0]] + [ln[:-1] if ln.endswith(",") and ln.count(",") == n + 1 else ln
                              for ln in lines[1:] if ln.strip()]
    try: return pd.read_csv(io.StringIO("\n".join(lines)), dtype=str)
    except Exception as e:
        FAILURES.append(f"parse_csv: {e}"); return pd.DataFrame()

def num(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace(",", "", regex=False)
                         .str.replace("%", "", regex=False).str.strip()
                         .replace({"-": None, "--": None, "": None, "nan": None}), errors="coerce")

def third_wed(y, m):
    d = dt.date(y, m, 1); offset = (2 - d.weekday()) % 7
    return d + dt.timedelta(days=offset + 14)

# ---- TX 日盤近月 ----
def parse_fut(text):
    df = parse_csv(text)
    if df.empty: return df
    df.columns = [c.strip() for c in df.columns]
    out = pd.DataFrame({
        "date": pd.to_datetime(df["交易日期"], errors="coerce").dt.normalize(),
        "contract_month": df["到期月份(週別)"].astype(str).str.strip(),
        "session": df["交易時段"].astype(str).str.strip(),
        "close": num(df["收盤價"]), "settle": num(df["結算價"]),
        "oi": num(df["未沖銷契約數"]), "volume": num(df["成交量"])})
    out = out[(out.session == "一般") & out.contract_month.str.fullmatch(r"\d{6}")
              & out.date.notna() & (out.close > 0)].copy()
    if out.empty: return out
    out["ym"] = out.date.dt.strftime("%Y%m")
    total_oi = out.groupby("date").oi.sum().rename("tx_oi_total")
    front = (out[out.contract_month >= out.ym]
             .sort_values(["date", "contract_month"])
             .drop_duplicates("date", keep="first").set_index("date"))
    res = pd.DataFrame({
        "tx_contract_month": front.contract_month, "tx_close": front.close,
        "tx_settle": front.settle, "tx_oi_front": front.oi,
        "tx_volume_front": front.volume}).join(total_oi)
    res["tx_days_to_expiry"] = [
        (third_wed(int(cm[:4]), int(cm[4:])) - d.date()).days
        for d, cm in zip(res.index, res.tx_contract_month)]
    return res

def parse_pc(text):
    df = parse_csv(text)
    if df.empty: return df
    df.columns = [c.strip() for c in df.columns]
    out = pd.DataFrame({
        "date": pd.to_datetime(df["日期"], errors="coerce").dt.normalize(),
        "txo_put_volume": num(df["賣權成交量"]), "txo_call_volume": num(df["買權成交量"]),
        "pc_volume_ratio": num(df["買賣權成交量比率%"]) / 100,
        "txo_put_oi": num(df["賣權未平倉量"]), "txo_call_oi": num(df["買權未平倉量"]),
        "pc_oi_ratio": num(df["買賣權未平倉量比率%"]) / 100}).dropna(subset=["date"])
    return out.drop_duplicates("date").set_index("date")

def parse_contracts(text, prefix):
    """三大法人淨未平倉口數 -> {prefix}_{foreign,trust,dealer}_net_oi"""
    df = parse_csv(text)
    if df.empty: return df
    df.columns = [c.strip() for c in df.columns]
    who = {"外資及陸資": "foreign", "投信": "trust", "自營商": "dealer"}
    out = pd.DataFrame({
        "date": pd.to_datetime(df["日期"], errors="coerce").dt.normalize(),
        "who": df["身份別"].astype(str).str.strip().map(who),
        "net": num(df["多空未平倉口數淨額"])}).dropna(subset=["date", "who"])
    if out.empty: return out
    piv = out.pivot_table(index="date", columns="who", values="net", aggfunc="last")
    piv.columns = [f"{prefix}_{c}_net_oi_taifex" for c in piv.columns]
    return piv

# ---- TWSE FMTQIK 現貨 ----
def twse_month(m_start, raw_dir, sleep, force):
    cache = raw_dir / f"fmtqik_{m_start:%Y%m}.json"
    is_current = m_start >= dt.date.today().replace(day=1)
    if cache.exists() and not force and not is_current:
        return json.loads(cache.read_text())
    raw = fetch("https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK",
                params={"date": m_start.strftime("%Y%m%d"), "response": "json"}, sleep=sleep)
    try:
        j = json.loads(raw) if raw else {}
        assert j.get("stat") == "OK" and j.get("data")
    except Exception:
        FAILURES.append(f"fmtqik {m_start:%Y-%m}: invalid response")
        return json.loads(cache.read_text()) if cache.exists() else {}
    cache.write_bytes(raw); return j

def parse_fmtqik(j):
    rows = []
    for r in j.get("data", []):
        roc = r[0].split("/")  # 民國年
        rows.append({"date": pd.Timestamp(int(roc[0]) + 1911, int(roc[1]), int(roc[2])),
                     "twse_turnover_twd": float(r[2].replace(",", "")),
                     "taiex_close": float(r[4].replace(",", ""))})
    if not rows: return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("date").set_index("date")

# ---- FinMind 法人淨 OI（補 3 年以前）----
def finmind_year(dataset, data_id, year, raw_dir, sleep, force):
    cache = raw_dir / f"{dataset}_{year}.json"
    is_current = year >= dt.date.today().year
    if cache.exists() and not force and not is_current:
        return json.loads(cache.read_text()).get("data", [])
    raw = fetch("https://api.finmindtrade.com/api/v4/data",
                params={"dataset": dataset, "start_date": f"{year}-01-01",
                        "end_date": f"{year}-12-31", "data_id": data_id}, sleep=sleep)
    try:
        j = json.loads(raw) if raw else {}
        assert j.get("status") == 200
    except Exception:
        FAILURES.append(f"finmind {dataset} {year}: invalid response")
        return json.loads(cache.read_text()).get("data", []) if cache.exists() else []
    cache.write_bytes(raw); return j.get("data", [])

def finmind_foreign_net(rows, prefix):
    df = pd.DataFrame(rows)
    if df.empty: return df
    df = df[df.institutional_investors.astype(str).isin(
        ["外資", "外資及陸資", "Foreign_Investor"])].copy()
    if df.empty: return df
    df["date"] = pd.to_datetime(df.date).dt.normalize()
    df["net"] = (pd.to_numeric(df.long_open_interest_balance_volume)
                 - pd.to_numeric(df.short_open_interest_balance_volume))
    if "call_put" in df.columns:
        # TAIFEX 選擇權法人淨OI口徑 = 買權淨 - 賣權淨（方向性：多買權/空賣權為多方），
        # 2023-12-12~2026-12-11 重疊 727 日與 TAIFEX 逐日完全一致驗證；call+put 則不符。
        df.loc[df.call_put.astype(str).str.contains("賣"), "net"] *= -1
    return df.groupby("date").net.sum().rename(f"{prefix}_foreign_net_oi_finmind").to_frame()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2017-01-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=str(HERE / "taifex_basis_oi.csv"))
    ap.add_argument("--manifest", default=str(HERE / "taifex_basis_oi.manifest.json"))
    ap.add_argument("--margin-csv", default=str(HERE.parent / "e1_run/data/margin.csv"))
    ap.add_argument("--seed-cache", default=str(HERE.parent / "tx_night_cache"))
    a = ap.parse_args()
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    raw_t, raw_w, raw_f = HERE/"raw/taifex", HERE/"raw/twse", HERE/"raw/finmind"
    for d in (raw_t, raw_w, raw_f): d.mkdir(parents=True, exist_ok=True)
    seed = Path(a.seed_cache) if Path(a.seed_cache).exists() else None
    # 法人端點 3 年限制：起日夾到 end-3年（實測 2026-12-12 查 2023-12-12 可、12-01 不可）
    try: cutoff = end.replace(year=end.year - 3)
    except ValueError: cutoff = end.replace(year=end.year - 3, day=28)

    frames = {"fut": [], "pc": [], "futc": [], "optc": [], "twse": []}
    for ms, me in months(start, end):
        print(f"[{ms:%Y-%m}]", flush=True)
        frames["fut"].append(parse_fut(taifex_month("fut", ms, me, raw_t, a.sleep, a.force, seed)))
        frames["pc"].append(parse_pc(taifex_month("pc", ms, me, raw_t, a.sleep, a.force)))
        if me >= cutoff:
            cs = max(ms, cutoff)
            frames["futc"].append(parse_contracts(
                taifex_month("futc", cs, me, raw_t, a.sleep, a.force), "fut"))
            frames["optc"].append(parse_contracts(
                taifex_month("optc", cs, me, raw_t, a.sleep, a.force), "opt"))
        frames["twse"].append(parse_fmtqik(twse_month(ms, raw_w, a.sleep, a.force)))

    fm = {"fut": [], "opt": []}
    for y in range(start.year, end.year + 1):
        fm["fut"].append(finmind_foreign_net(finmind_year(
            "TaiwanFuturesInstitutionalInvestors", "TX", y, raw_f, a.sleep, a.force), "fut"))
        fm["opt"].append(finmind_foreign_net(finmind_year(
            "TaiwanOptionInstitutionalInvestors", "TXO", y, raw_f, a.sleep, a.force), "opt"))

    def cat(fs):
        fs = [f for f in fs if f is not None and not f.empty]
        if not fs: return pd.DataFrame()
        d = pd.concat(fs); return d[~d.index.duplicated(keep="last")].sort_index()

    df = cat(frames["twse"]).join(cat(frames["fut"]), how="outer")
    for k in ("pc", "futc", "optc"):
        df = df.join(cat(frames[k]), how="left")
    for k in ("fut", "opt"):
        df = df.join(cat(fm[k]), how="left")
    df = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    df = df[df.taiex_close.notna() | df.tx_close.notna()].sort_index()

    df["basis"] = df.tx_close - df.taiex_close
    df["basis_pct"] = df.basis / df.taiex_close
    df["basis_settle"] = df.tx_settle - df.taiex_close
    df["basis_settle_pct"] = df.basis_settle / df.taiex_close
    df["txo_oi_total"] = df.txo_put_oi + df.txo_call_oi
    for p in ("fut", "opt"):
        t, f = f"{p}_foreign_net_oi_taifex", f"{p}_foreign_net_oi_finmind"
        for c in (t, f):
            if c not in df: df[c] = pd.NA
        df[f"{p}_foreign_net_oi"] = df[t].fillna(df[f])
        df[f"{p}_foreign_oi_source"] = ["taifex" if pd.notna(x) else
                                        ("finmind" if pd.notna(y) else None)
                                        for x, y in zip(df[t], df[f])]

    # 融資（沿用既有 margin.csv）+ trailing proxy
    margin_note = "margin.csv not found"
    mp = Path(a.margin_csv)
    if mp.exists():
        mg = pd.read_csv(mp, parse_dates=["date"]).set_index("date").sort_index()
        df = df.join(mg[["margin_bal", "margin_units", "short_units"]], how="left")
        margin_note = (f"沿用 {mp}（FinMind TaiwanStockTotalMarginPurchaseShortSale，"
                       f"{mg.index.min().date()}~{mg.index.max().date()}，{len(mg)} 列）；"
                       "TWSE MI_MARGN 逐日端點可查證當期值（如 2026-12-11 融資金額"
                       " 423,824,097 仟元與 margin.csv 一致），未逐日重抓歷史。")
        df["margin_bal_chg5"] = df.margin_bal.pct_change(5)
        df["margin_liq_press_raw"] = (-df.margin_bal_chg5).clip(lower=0)
        df["margin_bal_dev60"] = df.margin_bal / df.margin_bal.rolling(60).mean() - 1
        df["margin_to_turnover20"] = (df.margin_bal
                                      / df.twse_turnover_twd.rolling(20).mean())
        df["short_to_margin_units"] = df.short_units / df.margin_units

    df["feature_available_at_cst"] = [f"{d:%Y-%m-%d} 21:30:00" for d in df.index]
    df.index.name = "date"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, date_format="%Y-%m-%d")

    # TAIFEX vs FinMind 重疊核對
    xcheck = {}
    for p in ("fut", "opt"):
        t, f = df[f"{p}_foreign_net_oi_taifex"], df[f"{p}_foreign_net_oi_finmind"]
        both = t.notna() & f.notna()
        xcheck[p] = {"overlap_rows": int(both.sum()),
                     "exact_match_rows": int((t[both] == f[both]).sum()),
                     "max_abs_diff": float((t[both] - f[both]).abs().max()) if both.any() else None}
    manifest = {
        "generated_at_cst": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S"),
        "output": str(a.out), "rows": int(len(df)),
        "date_range": [str(df.index.min().date()), str(df.index.max().date())],
        "columns": list(df.columns),
        "coverage_non_null": {c: int(df[c].notna().sum()) for c in df.columns},
        "coverage_range": {c: ([str(df.index[df[c].notna()].min().date()),
                                str(df.index[df[c].notna()].max().date())]
                               if df[c].notna().any() else None) for c in df.columns},
        "feature_available_at_cst": "交易日 D 21:30（盤後保守時點，整列共用）",
        "lag_rule": ("盤前 origin D+1 08:30 起可用（用截至 D 的列）；歷史回補無法存證"
                     "當時公布時刻，法人/融資/PC 驗證須另跑額外 lag 1 交易日敏感度。"
                     "basis 為 D 日盤收盤（13:45）與現貨收盤（13:30）同日對齊，"
                     "結算週 basis 受除息/結算扭曲，用 tx_days_to_expiry 標記。"),
        "sources": {
            "tx_close/settle/oi": "TAIFEX futDataDown TX 一般時段，近月=到期月>=當月之最近月；tx_oi_total=全月契約 OI 合計",
            "taiex_close/turnover": "TWSE FMTQIK 月檔（官方發行量加權股價指數收盤、成交金額）；非 Yahoo",
            "txo_oi/pc_ratio": "TAIFEX pcRatioDown 彙總（未抓 optDataDown 逐履約價，約3MB/5日）",
            "fut/opt 法人淨OI": f"TAIFEX fut/optContractsDateDown（僅近3年，起日>={cutoff}，實測限制）為主，FinMind 法人部位補早期；重疊核對見 crosscheck",
            "margin": margin_note,
        },
        "crosscheck_taifex_vs_finmind_foreign_net_oi": xcheck,
        "unavailable": {
            "margin_maintenance_ratio_official": (
                "不可得（歷史序列）：TWSE 未以穩定官方序列公布整體融資維持率供回補，"
                "歷來僅市場動盪時偶發新聞稿揭露單點；2026-09 起臺股儀表板有當期"
                "全市場擔保維持率，但無經查證之歷史回補端點。不用媒體/民間彙整數字回填。"
                "替代 proxy：margin_bal_chg5、margin_liq_press_raw（下跌去槓桿強度）、"
                "margin_bal_dev60、margin_to_turnover20（融資餘額/20日均成交金額，"
                "槓桿水位相對流動性；上市總市值無穩定官方日序列端點經查證，"
                "故不用 margin/市值比）、short_to_margin_units。"),
            "foreign_net_oi_before_cutoff_taifex": f"TAIFEX 法人端點僅近 3 年（>={cutoff}）；更早以 FinMind 補（其法人部位自 2018-06-05 起，2017 年查詢回空），source 欄標記；2017-01-03~2018-06-04 外資期貨/選擇權淨OI兩來源皆不可得、留空不回填。選擇權淨OI口徑=買權淨-賣權淨（方向性）。",
            "txo_strike_level_oi": "未建（optDataDown 逐履約價量大）；彙總 call/put OI 與 PC ratio 已建。",
        },
        "raw_cache": {d: len(list((HERE/'raw'/d).glob('*'))) for d in ("taifex", "twse", "finmind")},
        "failures": FAILURES,
        "rerun": "python3 fetch_taifex_basis_oi.py [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--force]（快取增量，當月/當年自動重抓）",
        "constraints": "不改正式模型、不寫 Supabase、不碰 holdout、無密鑰；僅公開端點。",
    }
    Path(a.manifest).write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"[DONE] {len(df)} rows {df.index.min().date()}~{df.index.max().date()} -> {a.out}")
    print(f"manifest -> {a.manifest}; failures={len(FAILURES)}")
    print(df[["taiex_close", "tx_close", "basis_pct", "pc_oi_ratio",
              "fut_foreign_net_oi", "opt_foreign_net_oi"]].tail(3).to_string())

if __name__ == "__main__":
    main()
