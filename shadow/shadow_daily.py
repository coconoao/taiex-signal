#!/usr/bin/env python3
"""Shadow 每日五組預測產出（盤前、append-only、08:30 CST 前鎖定）。

A 正式(全特徵 Ridge a25) / B E6(籌碼x16) / C GBDT確認(只記錄) /
D 夜盤版(B+夜盤4欄x1，長線)。依 shadow/registration.json 凍結規格。
E M1 殘差隔日版（shadow/m1-registration.json 凍結，2026-12-15 起算、
不回填 12/14，此前 E 欄位 null 不計數）：特徵=Xf(22欄)+has_night_session
（排除三欄夜盤報酬），目標 r=y-beta*tx_night_ret，beta 逐期限僅訓練窗
has_night=1 列過原點 OLS clip[0,1.5]，E6 籌碼懲罰 x16、Ridge alpha25、
scaler 只 fit 訓練窗；pred=beta*night_ret(has_night=0 時 0)+ridge 預測。
A-D 邏輯不因 E 加入而改變。
資料：--cache-dir 內四 CSV（Supabase GET 快取）+ 夜盤特徵即時抓取。
不寫 Supabase、不改正式模型。休市日（週末/TWSE 平日休市，見 shadow_record
TWSE_HOLIDAYS）直接跳過不產列；登記起始日 2026-12-14 前只產 test 列、
不計入正式 origins；未來 origin 與起始日後回填一律拒絕。
用法：python shadow/shadow_daily.py --cache-dir /tmp/taiex-shadow-cache [--origin YYYY-MM-DD]
"""
from __future__ import annotations
import argparse, json, os, sys
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "e1_run")); sys.path.insert(0, str(Path(__file__).parent))
from e1_premarket_ablation import build_panel, full_features, HORIZONS, EMBARGO  # noqa
from shadow_record import (append_prediction, classify_origin,  # noqa
                           previous_trading_day, START_ORIGIN)

CHIP_PREFIX = ("chips:", "margin:", "futures:")
NIGHT_COLS = ["tx_night_ret", "tx_night_open_gap", "tx_night_intra_ret", "has_night_session"]
ALPHA = 25.0
CST = timezone(timedelta(hours=8))
# E 組 M1 殘差（shadow/m1-registration.json 凍結；改規格視同重新起算）
E_START_ORIGIN = date(2026, 12, 15)
MODEL_VERSION_E = "ridge-direct-3session-v3-chips-shrink16+residual-m1-beta-txnight"
BETA_CLIP = (0.0, 1.5)
BETA_MIN_NIGHT_ROWS = 50  # 訓練窗 has_night=1 列 <=50 時 beta fallback=1.0（同 dev M1）

def origin_nan_report(Xf, sources):
    """origin 列（最後一列）特徵 NaN 檢查。

    chips/futures 在 build_panel 無 ffill：Supabase cache 若缺 D-1 盤後列
    （或該列值為空），origin 列籌碼/期貨特徵即 NaN，Ridge predict 會以
    sklearn「Input X contains NaN」崩潰（2026-12-15 首跑實證）。凍結規格
    不允許 ffill 假造 D-1 籌碼，故產預測前先檢查：有 NaN 就回報缺欄與
    各來源最後非空日期並跳過（缺日註記、不回填），不崩潰、不產假列。
    sources: {名稱: DataFrame}，回傳 None（無 NaN）或診斷 dict。"""
    last = Xf.iloc[-1]
    nan_cols = [str(c) for c in Xf.columns if not np.isfinite(last[c])]
    if not nan_cols:
        return None
    last_dates = {}
    for name, df in sources.items():
        nn = df.dropna(how="all")
        last_dates[name] = nn.index[-1].strftime("%Y-%m-%d") if len(nn) else None
    return {"nan_features": nan_cols, "source_last_dates": last_dates}

def formal_lock_time_ok(now, origin_date) -> bool:
    """時間窗防護（2026-12-17 藍定版）：台北 05:00 前不鎖 formal 列。

    2026-12-16 排程延遲跨午夜、01:04 就鎖列，夜盤未收完（05:00 結束）
    致 D/E 夜盤特徵零填。origin 為當日時，05:00 前一律拒絕產列
    （不產 test 列冒充、不回填），等排程/備援在 05:00 後重跑。"""
    if origin_date != now.date():
        return True
    return (now.hour, now.minute, now.second) >= (5, 0, 0)

def ridge_pred(Xtr, ytr, Xte, penalty):
    sc = StandardScaler().fit(Xtr)
    m = Ridge(alpha=ALPHA).fit(sc.transform(Xtr) / np.sqrt(penalty), ytr)
    return float(m.predict(sc.transform(Xte) / np.sqrt(penalty))[0])

def e_active_for(origin_date) -> bool:
    """E 組自 E_START_ORIGIN 起算；此前不產 E 預測、不回填、不計數。"""
    return origin_date >= E_START_ORIGIN

def build_e_features(Xf, Xd):
    """E 特徵 = Xf(22欄) + has_night_session（排除三欄夜盤報酬）。

    懲罰：籌碼欄（chips:/margin:/futures:）x16、其餘含 has_night_session x1，
    與 B/D 的 E6 收縮一致。回傳 (Xe, pen_e)。"""
    Xe = Xf.assign(has_night_session=Xd["has_night_session"].values)
    pen_e = np.array([16.0 if c.startswith(CHIP_PREFIX) else 1.0 for c in Xe.columns])
    return Xe, pen_e

def estimate_beta(ytr, night_ret_tr, has_tr) -> float:
    """beta：僅訓練窗 has_night=1（且有限值）列，y 對 tx_night_ret 過原點 OLS，
    clip[0,1.5]；可用列 <=50 或分母為 0 時 fallback=1.0（同 dev M1 凍結規格）。"""
    ytr = np.asarray(ytr, dtype=float)
    night_ret_tr = np.asarray(night_ret_tr, dtype=float)
    m = (np.asarray(has_tr, dtype=float) > 0) & np.isfinite(ytr) & np.isfinite(night_ret_tr)
    denom = float(np.sum(night_ret_tr[m] ** 2))
    if m.sum() <= BETA_MIN_NIGHT_ROWS or denom <= 0:
        return 1.0
    beta = float(np.sum(night_ret_tr[m] * ytr[m]) / denom)
    return float(np.clip(beta, *BETA_CLIP))

def m1_pred(Xtr, ytr, Xte, penalty, night_ret_tr, has_tr, night_ret_te, has_te):
    """E 組 M1 單期限預測，回傳 (pred, beta)。

    目標 r = y - beta*tx_night_ret*has_night（has=0 列 beta 項為 0）；
    Ridge(alpha=25, scaler 只 fit 訓練窗, 籌碼懲罰 x16) 預測 r；
    pred = beta*night_ret_te（has_te=0 時 0）+ ridge 預測。"""
    ytr = np.asarray(ytr, dtype=float)
    night_ret_tr = np.asarray(night_ret_tr, dtype=float)
    has_tr = (np.asarray(has_tr, dtype=float) > 0).astype(float)
    beta = estimate_beta(ytr, night_ret_tr, has_tr)
    resid_tr = ytr - beta * night_ret_tr * has_tr
    pred_resid = ridge_pred(Xtr, resid_tr, Xte, penalty)
    beta_term = beta * float(night_ret_te) if float(has_te) > 0 else 0.0
    return float(beta_term + pred_resid), beta

def gbdt_pred(Xtr, ytr, Xte):
    kw = dict(learning_rate=0.03, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
              l2_regularization=1.0, max_features=0.8, early_stopping=False, random_state=42)
    clf = HistGradientBoostingClassifier(**kw).fit(Xtr, (ytr > 0).astype(int))
    reg = HistGradientBoostingRegressor(**kw).fit(Xtr, np.abs(ytr))
    p = float(clf.predict_proba(Xte)[0, 1]); mag = max(float(reg.predict(Xte)[0]), 0.0)
    return (2 * p - 1) * mag

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--origin", default=None, help="預設台北今日")
    ap.add_argument("--record", default=str(Path(__file__).parent / "records" / "shadow_daily.jsonl"))
    args = ap.parse_args()
    now = datetime.now(CST)
    origin = pd.Timestamp(args.origin) if args.origin else pd.Timestamp(now.date())
    cls = classify_origin(origin.date())
    if not cls["is_trading_day"]:
        print(json.dumps({"skipped": True, "reason": "non_trading_day",
                          "forecast_origin": origin.strftime("%Y-%m-%d"),
                          **cls}, ensure_ascii=False))
        return
    if cls["counts_as_origin"] and not formal_lock_time_ok(now, origin.date()):
        print(json.dumps({"skipped": True, "reason": "before_0500_formal_lock_guard",
                          "forecast_origin": origin.strftime("%Y-%m-%d"),
                          "now_cst": now.isoformat(), **cls}, ensure_ascii=False))
        return
    if origin.date() > now.date():
        raise SystemExit(f"origin {origin.date()} 為未來日期，拒絕產出")
    if START_ORIGIN <= origin.date() < now.date():
        raise SystemExit(f"origin {origin.date()} 已過且在登記起始日後，"
                         "不回填正式 origins（缺日註記、順延累計）")
    cache = Path(args.cache_dir)
    load = lambda n: pd.read_csv(cache / n, parse_dates=[0]).set_index(pd.read_csv(cache / n, nrows=0).columns[0])
    mkt = load("market_history.csv")
    # panel 列日期 = origin 日 D（base=D-1 收盤、國際 <D、籌碼 D-1 盤後）。
    # 原始資料盤前只到 D-1，須補 origin 列才不會誤用 D-1 盤前特徵
    # （2026-12-12 查證：舊版 base 停在 D-2、整組預測落後一交易日）。
    # TAIEX origin 格填 D-1 收盤作 placeholder 只為讓 cal 含 origin 列；
    # 特徵只用 base 與 <D 國際/籌碼，target 訓練 purge 排除尾端，不受污染。
    raw_last = mkt["TAIEX"].dropna().index[-1].date()
    expected_last = previous_trading_day(origin.date())
    if raw_last != expected_last:
        print(json.dumps({"skipped": True, "reason": "panel_date_mismatch",
                          "forecast_origin": origin.strftime("%Y-%m-%d"),
                          "panel_last_date": raw_last.isoformat(),
                          "expected_panel_last_date": expected_last.isoformat(),
                          **cls}, ensure_ascii=False))
        return
    mkt.loc[origin, "TAIEX"] = float(mkt["TAIEX"].dropna().iloc[-1])
    mkt = mkt.sort_index()
    chips, margin, futures = load("chips.csv"), load("margin.csv"), load("futures.csv")
    panel = build_panel(mkt, chips, margin, futures)
    assert panel.index[-1] == origin and panel["base"].iloc[-1] == mkt["TAIEX"].dropna().iloc[-2], f"panel_last={panel.index[-1]} origin={origin} base={panel['base'].iloc[-1]} taiex_dropna_m2={mkt['TAIEX'].dropna().iloc[-2]}"
    Xf = full_features(panel)
    nan_report = origin_nan_report(Xf, {"market_history": mkt, "chips": chips,
                                        "margin": margin, "futures": futures})
    if nan_report is not None:
        print(json.dumps({"skipped": True, "reason": "origin_feature_nan",
                          "forecast_origin": origin.strftime("%Y-%m-%d"),
                          "expected_source_last_date": expected_last.isoformat(),
                          **nan_report, **cls}, ensure_ascii=False))
        return
    # 夜盤：歷史檔缺 origin 列時即時抓 TAIFEX（蓋章 origin 日、05:00 結束）；
    # 抓取失敗才用缺失 0+indicator（不 ffill、不假造）。
    def load_night():
        return pd.read_csv(ROOT / "tx_night_features.csv", parse_dates=["date"]).set_index("date")[NIGHT_COLS] \
            if (ROOT / "tx_night_features.csv").exists() else pd.DataFrame(columns=NIGHT_COLS)
    night = load_night()
    night_note = "night_file"
    if origin not in night.index or not float(night.loc[origin, "has_night_session"] or 0):
        try:
            sys.path.insert(0, str(ROOT / "data-backup"))
            from incremental_update import update_night
            fails, warns = [], []
            update_night(ROOT, origin.date(), fails, warns)
            night = load_night()
            night_note = "night_live_fetch" + (f" fails={fails}" if fails else "")
        except Exception as e:  # noqa: BLE001
            night_note = f"night_fetch_error:{type(e).__name__}"
    if origin not in night.index or not float(night.loc[origin, "has_night_session"] or 0):
        night_note += ";night_missing_zero_indicator"
    Xd = Xf.join(night.reindex(Xf.index)).fillna({c: 0.0 for c in NIGHT_COLS})
    chip_pen = np.array([16.0 if c.startswith(CHIP_PREFIX) else 1.0 for c in Xf.columns])
    pen_d = np.concatenate([chip_pen, np.ones(len(NIGHT_COLS))])
    # E 組 M1：特徵 Xf+has_night_session；起始日前不產預測（欄位 null、不計數）
    Xe, pen_e = build_e_features(Xf, Xd)
    e_active = e_active_for(origin.date())
    night_ret_all = Xd["tx_night_ret"].values.astype(float)
    has_night_all = Xd["has_night_session"].values.astype(float)
    # origin 列 = 面板最後一列（D 盤前特徵）；訓練只用標籤成熟列（purge h+EMBARGO）
    preds = {}
    preds_e = {f"pred_e_m1_d{h}": None for h in HORIZONS}
    betas_e = {f"beta_e_m1_d{h}": None for h in HORIZONS}
    for h in HORIZONS:
        y = panel[f"target_ret_h{h}"]
        train_idx = np.flatnonzero(y.notna().values & Xf.notna().all(axis=1).values)
        train_idx = train_idx[train_idx < len(panel) - 1 - h - EMBARGO]
        Xtr, ytr = Xf.values[train_idx], y.values[train_idx]
        xte = Xf.values[[-1]]
        preds[f"pred_a_d{h}"] = ridge_pred(Xtr, ytr, xte, np.ones(Xf.shape[1]))
        preds[f"pred_b_d{h}"] = ridge_pred(Xtr, ytr, xte, chip_pen)
        preds[f"pred_c_d{h}"] = gbdt_pred(Xtr, ytr, xte)
        preds[f"pred_d_d{h}"] = ridge_pred(Xd.values[train_idx], ytr, Xd.values[[-1]], pen_d)
        if e_active:
            # 與 A-D 同 train_idx（標籤成熟 + purge）；beta 逐期限各自估計
            pred_e, beta_e = m1_pred(
                Xe.values[train_idx], ytr, Xe.values[[-1]], pen_e,
                night_ret_all[train_idx], has_night_all[train_idx],
                night_ret_all[-1], has_night_all[-1])
            assert np.isfinite(pred_e) and BETA_CLIP[0] <= beta_e <= BETA_CLIP[1]
            preds_e[f"pred_e_m1_d{h}"] = pred_e
            betas_e[f"beta_e_m1_d{h}"] = beta_e
    row = {
        "forecast_origin": origin.strftime("%Y-%m-%d"),
        "feature_available_at": now.isoformat(),
        "prediction_generated_at": now.isoformat(),
        "base_close": float(panel["base"].iloc[-1]),
        "data_quality": "ok" if Xf.iloc[-1].notna().all() else "feature_nan",
        "code_commit": os.environ.get("GITHUB_SHA", "local"),
        "model_version_a": "ridge-direct-3session-v2",
        "model_version_b": "ridge-direct-3session-v3-chips-shrink16",
        "model_version_c": "histgb-twostage-confirm-only",
        "model_version_d": "ridge-direct-3session-v3-chips-shrink16+txnight-x1",
        "model_version_e": MODEL_VERSION_E,
        **preds,
        **preds_e,
        **betas_e,
        "strong_b_d1": abs(preds["pred_b_d1"]) >= 0.005,
        "strong_d_d1": abs(preds["pred_d_d1"]) >= 0.005,
        "strong_e_m1_d1": (abs(preds_e["pred_e_m1_d1"]) >= 0.005) if e_active else None,
        "e_record_status": "formal" if e_active else "pre_start_excluded",
        "e_counts_as_origin": bool(e_active and cls["counts_as_origin"]),
        "e_has_night_session": float(has_night_all[-1]),
        "e_tx_night_ret": float(night_ret_all[-1]),
        "confirm_c": False,
        "rv20": float(panel["rv20"].iloc[-1]),
        "suggested_size_ref": 0.0, "short_discount_flag": preds["pred_b_d1"] < 0,
        "gap_too_large_flag": False,
        **cls,
        "notes": ("actions shadow daily; fugle key present" if os.environ.get("FUGLE_API_KEY")
                  else "actions shadow daily") + f"; {night_note}"
                 + ("; TEST record before start_origin, excluded from origins"
                    if cls["record_status"] == "test" else "")
                 + ("; E M1 counted from 2026-12-15" if e_active
                    else "; E M1 pre-start excluded, no backfill"),
    }
    assert all(np.isfinite(v) for v in preds.values()), preds
    append_prediction(Path(args.record), row)
    print(json.dumps({k: row[k] for k in ("forecast_origin", "record_status",
                      "counts_as_origin", "pred_a_d1", "pred_b_d1",
                      "pred_c_d1", "pred_d_d1", "pred_e_m1_d1",
                      "beta_e_m1_d1", "e_counts_as_origin")}, ensure_ascii=False))

if __name__ == "__main__":
    main()
