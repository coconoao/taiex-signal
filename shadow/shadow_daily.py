#!/usr/bin/env python3
"""Shadow 每日四組預測產出（盤前、append-only、08:30 CST 前鎖定）。

A 正式(全特徵 Ridge a25) / B E6(籌碼x16) / C GBDT確認(只記錄) /
D 夜盤版(B+夜盤4欄x1)。依 shadow/registration.json 凍結規格。
資料：--cache-dir 內四 CSV（Supabase GET 快取）+ 夜盤特徵即時抓取。
不寫 Supabase、不改正式模型。休市日（週末/TWSE 平日休市，見 shadow_record
TWSE_HOLIDAYS）直接跳過不產列；登記起始日 2026-12-14 前只產 test 列、
不計入正式 origins；未來 origin 與起始日後回填一律拒絕。
用法：python shadow/shadow_daily.py --cache-dir /tmp/taiex-shadow-cache [--origin YYYY-MM-DD]
"""
from __future__ import annotations
import argparse, json, os, sys
from datetime import datetime, timezone, timedelta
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

def ridge_pred(Xtr, ytr, Xte, penalty):
    sc = StandardScaler().fit(Xtr)
    m = Ridge(alpha=ALPHA).fit(sc.transform(Xtr) / np.sqrt(penalty), ytr)
    return float(m.predict(sc.transform(Xte) / np.sqrt(penalty))[0])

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
    panel = build_panel(mkt, load("chips.csv"), load("margin.csv"), load("futures.csv"))
    assert panel.index[-1] == origin and panel["base"].iloc[-1] == mkt["TAIEX"].iloc[-2]
    Xf = full_features(panel)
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
    # origin 列 = 面板最後一列（D 盤前特徵）；訓練只用標籤成熟列（purge h+EMBARGO）
    preds = {}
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
        **preds,
        "strong_b_d1": abs(preds["pred_b_d1"]) >= 0.005,
        "strong_d_d1": abs(preds["pred_d_d1"]) >= 0.005,
        "confirm_c": False,
        "rv20": float(panel["rv20"].iloc[-1]),
        "suggested_size_ref": 0.0, "short_discount_flag": preds["pred_b_d1"] < 0,
        "gap_too_large_flag": False,
        **cls,
        "notes": ("actions shadow daily; fugle key present" if os.environ.get("FUGLE_API_KEY")
                  else "actions shadow daily") + f"; {night_note}"
                 + ("; TEST record before start_origin, excluded from origins"
                    if cls["record_status"] == "test" else ""),
    }
    append_prediction(Path(args.record), row)
    print(json.dumps({k: row[k] for k in ("forecast_origin", "record_status",
                      "counts_as_origin", "pred_a_d1", "pred_b_d1",
                      "pred_c_d1", "pred_d_d1")}, ensure_ascii=False))

if __name__ == "__main__":
    main()
