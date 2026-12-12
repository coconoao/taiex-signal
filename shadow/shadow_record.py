#!/usr/bin/env python3
"""Shadow 每日記錄管線（append-only JSONL，不影響正式站）。

流程：盤前 append_prediction() 鎖定四組預測 -> 標籤成熟 append_actual()
（只寫實際值、引用 origin，不改預測列）-> 每週 weekly_summary() 管線/熔斷檢查。
正式管線部署（Actions 排程等）需藍另行批准；本模組先供 workspace 記錄與驗證。
用法：python3 shadow_record.py --self-test | --weekly [path]
"""
from __future__ import annotations
import argparse, json, sys
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

GROUPS = ("a", "b", "c", "d")
# 登記起始 origin（shadow/registration.json start_origin）；此前一律 test、不計數。
START_ORIGIN = date(2026, 12, 14)
# TWSE 平日休市（週末另判）。來源：TWSE 官方休市表整理（2026 全年 + 2027），
# 2026-12-12 查證。每年須更新次年清單；颱風等臨時休市不在表內，
# 發生時以 annotation 列標記該 origin 排除（weekly_summary 會扣除）。
TWSE_HOLIDAYS = frozenset({
    # 2026
    "2026-01-01", "2026-02-12", "2026-02-13", "2026-02-16", "2026-02-17",
    "2026-02-18", "2026-02-19", "2026-02-20", "2026-02-27", "2026-04-03",
    "2026-04-06", "2026-05-01", "2026-06-19", "2026-09-25", "2026-09-28",
    "2026-10-09", "2026-10-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-02-02", "2027-02-03", "2027-02-04", "2027-02-05",
    "2027-02-08", "2027-02-09", "2027-02-10", "2027-03-01", "2027-04-05",
    "2027-04-06", "2027-04-30", "2027-06-09", "2027-09-15", "2027-09-28",
    "2027-10-11", "2027-10-25", "2027-12-24", "2027-12-31",
})

def _as_date(value) -> date:
    if isinstance(value, date): return value
    return date.fromisoformat(str(value)[:10])

def is_trading_day(value) -> bool:
    """週一至週五且非 TWSE 平日休市。"""
    d = _as_date(value)
    return d.weekday() < 5 and d.isoformat() not in TWSE_HOLIDAYS

def classify_origin(value) -> dict:
    """origin 分類：formal（計數）/ test（起始日前）/ non_trading（休市）。

    起始日前的休市日同時標 test（record_status=test、is_trading_day=False），
    兩者都不計入正式 origins。"""
    d = _as_date(value)
    trading = is_trading_day(d)
    if d < START_ORIGIN:
        status = "test"
    elif not trading:
        status = "non_trading"
    else:
        status = "formal"
    return {"record_status": status, "is_trading_day": trading,
            "counts_as_origin": status == "formal"}

def previous_trading_day(value) -> date:
    d = _as_date(value) - timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d
PRED_FIELDS = ["forecast_origin", "feature_available_at", "prediction_generated_at",
               "base_close", "data_quality", "code_commit"] + \
              [f"model_version_{g}" for g in GROUPS] + \
              [f"pred_{g}_d{h}" for g in GROUPS for h in (1, 2, 3)] + \
              ["strong_b_d1", "strong_d_d1", "confirm_c", "rv20",
               "suggested_size_ref", "short_discount_flag", "gap_too_large_flag", "notes",
               "record_status", "is_trading_day", "counts_as_origin"]
ACTUAL_FIELDS = ["forecast_origin", "actual_open_d", "actual_close_d1", "actual_close_d2",
                 "actual_close_d3", "trade_decision", "instrument", "entry_time",
                 "entry_price", "entry_ref_price", "entry_slippage_pct", "exit_time",
                 "exit_price", "exit_slippage_pct", "contracts_or_shares", "notional_pct",
                 "fees_tax", "realized_pnl", "realized_ret_pct", "gap_at_entry_pct", "notes"]

def suggested_size(pred_b_d1: float, rv20: float) -> float:
    """登記凍結函數：clip(|pred|/rv20,0,1)*0.5，空訊號 x0.7。"""
    if rv20 <= 0: raise ValueError("rv20 must be > 0")
    size = min(abs(pred_b_d1) / rv20, 1.0) * 0.5
    return round(size * 0.7, 6) if pred_b_d1 < 0 else round(size, 6)

def gap_too_large(open_d: float, base_close: float, pred_b_d1: float) -> bool:
    gap = open_d / base_close - 1
    return abs(gap) > 0.015 or (abs(pred_b_d1) > 0 and abs(gap) > 0.8 * abs(pred_b_d1))

def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def load(path: Path) -> list[dict]:
    if not path.exists(): return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def append_prediction(path: Path, row: dict) -> dict:
    # 分類欄位由 origin 推導（舊呼叫端缺欄位時補上）；休市日拒絕寫入，
    # 起始日前只准 test。與推導不一致的標記一律拒絕，避免誤計正式 origins。
    cls = classify_origin(row["forecast_origin"])
    if not cls["is_trading_day"]:
        raise ValueError(f"origin {row['forecast_origin']} 為休市日，不得產出預測列")
    for k, v in cls.items():
        if k in row and row[k] is not None and row[k] != v:
            raise ValueError(f"分類欄位 {k}={row[k]!r} 與 origin 推導 {v!r} 不一致")
        row[k] = v
    missing = [f for f in PRED_FIELDS if f not in row]
    if missing: raise ValueError(f"預測列缺欄位：{missing}")
    if row["feature_available_at"] > row["prediction_generated_at"]:
        raise ValueError("look-ahead：feature_available_at 晚於 prediction_generated_at")
    existing = {r["forecast_origin"] for r in load(path) if r.get("kind") == "prediction"}
    if row["forecast_origin"] in existing:
        raise ValueError(f"origin {row['forecast_origin']} 已鎖定，不得改寫")
    row = {"kind": "prediction", **row}
    row["strong_b_d1"] = abs(row["pred_b_d1"]) >= 0.005
    row["strong_d_d1"] = abs(row["pred_d_d1"]) >= 0.005
    row["confirm_c"] = bool(row["strong_b_d1"] and abs(row["pred_c_d1"]) >= 0.005
                             and (row["pred_c_d1"] > 0) == (row["pred_b_d1"] > 0))
    row["suggested_size_ref"] = suggested_size(row["pred_b_d1"], row["rv20"])
    row["short_discount_flag"] = row["pred_b_d1"] < 0
    _append(path, row); return row

def append_actual(path: Path, row: dict) -> dict:
    if "forecast_origin" not in row: raise ValueError("實際值列缺 forecast_origin")
    origins = {r["forecast_origin"] for r in load(path) if r.get("kind") == "prediction"}
    if row["forecast_origin"] not in origins:
        raise ValueError("無對應預測列，不得回填")
    row = {"kind": "actual", **{k: row.get(k) for k in ACTUAL_FIELDS}}
    _append(path, row); return row

def _counts(r: dict, excluded: set) -> bool:
    # 舊列無分類欄位時以 origin 推導（起始日前/休市自動排除）；
    # annotation 列標記排除的 origin（臨時休市、測試列）一律不計。
    if r["forecast_origin"] in excluded: return False
    if "counts_as_origin" in r: return bool(r["counts_as_origin"])
    return classify_origin(r["forecast_origin"])["counts_as_origin"]

def weekly_summary(path: Path) -> dict:
    rows = load(path)
    excluded = {r["forecast_origin"] for r in rows
                if r.get("kind") == "annotation" and r.get("exclude_from_origins")}
    all_preds = [r for r in rows if r.get("kind") == "prediction"]
    preds = [r for r in all_preds if _counts(r, excluded)]
    acts = {r["forecast_origin"]: r for r in rows if r.get("kind") == "actual"}
    paired = [p for p in preds if p["forecast_origin"] in acts
              and acts[p["forecast_origin"]].get("actual_close_d1")]
    on_time = [p for p in preds if p["prediction_generated_at"][11:16] <= "08:30"]
    out = {"origins": len(preds), "paired_mature_d1": len(paired),
           "on_time_pct": round(100 * len(on_time) / len(preds), 2) if preds else None,
           "stale_or_nan": sum(p["data_quality"] != "ok" for p in preds),
           "excluded_records": len(all_preds) - len(preds),
           "excluded_origins": sorted(p["forecast_origin"] for p in all_preds
                                       if not _counts(p, excluded)),
           "circuit_breakers": []}
    # 熔斷：強訊號連錯 >=5（B 組 D+1）；20 日滾動 MAE 惡化 >2.5%（B vs A，三期限平均需標籤齊）
    streak = 0
    for p in paired:
        a = acts[p["forecast_origin"]]
        if p["strong_b_d1"]:
            hit = (p["pred_b_d1"] > 0) == (a["actual_close_d1"] / p["base_close"] - 1 > 0)
            streak = 0 if hit else streak + 1
            if streak >= 5: out["circuit_breakers"].append("strong_signal_consecutive_wrong>=5")
    full = [p for p in paired if acts[p["forecast_origin"]].get("actual_close_d3")]
    if len(full) >= 20:
        def mae(g): return mean(abs(p[f"pred_{g}_d{h}"] -
            (acts[p["forecast_origin"]][f"actual_close_d{h}"] / p["base_close"] - 1))
            for p in full[-20:] for h in (1, 2, 3))
        worsening = (mae("b") - mae("a")) / mae("a") * 100 if mae("a") else 0
        out["rolling20_b_vs_a_mae_worsening_pct"] = round(worsening, 3)
        if worsening > 2.5: out["circuit_breakers"].append("rolling20_mae_worsening>2.5%")
    return out

def self_test() -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shadow_daily.jsonl"
        base = {"forecast_origin": "2026-12-14", "feature_available_at": "2026-12-14T07:00+08:00",
                "prediction_generated_at": "2026-12-14T08:10+08:00", "base_close": 36814.39,
                "data_quality": "ok", "code_commit": "test", "rv20": 0.013, "notes": "",
                "gap_too_large_flag": False}
        for g in GROUPS:
            base[f"model_version_{g}"] = f"v-{g}"
            for h in (1, 2, 3): base[f"pred_{g}_d{h}"] = 0.006 * h
        base.update(strong_b_d1=None, strong_d_d1=None, confirm_c=None,
                    suggested_size_ref=None, short_discount_flag=None)
        row = append_prediction(path, dict(base))
        assert row["strong_b_d1"] and row["confirm_c"] and row["suggested_size_ref"] > 0
        try: append_prediction(path, dict(base)); assert False
        except ValueError: pass  # 鎖定不得改寫
        bad = dict(base, forecast_origin="2026-12-15",
                   feature_available_at="2026-12-15T09:00+08:00")
        try: append_prediction(path, bad); assert False
        except ValueError: pass  # look-ahead 擋下
        append_actual(path, {"forecast_origin": "2026-12-14", "actual_open_d": 37000,
                             "actual_close_d1": 37200, "trade_decision": "no_trade"})
        s = weekly_summary(path)
        assert s["origins"] == 1 and s["paired_mature_d1"] == 1 and s["on_time_pct"] == 100
        assert gap_too_large(37500, 36814.39, 0.006)
        # 交易日/分類：週六、平日休市、起始日前 test、起始日 formal
        assert not is_trading_day("2026-12-12") and not is_trading_day("2026-12-25")
        assert is_trading_day("2026-12-14") and is_trading_day("2026-12-31")
        assert classify_origin("2026-12-12") == {"record_status": "test",
            "is_trading_day": False, "counts_as_origin": False}
        assert classify_origin("2026-12-11")["record_status"] == "test"
        assert classify_origin("2026-12-25")["record_status"] == "non_trading"
        assert classify_origin("2026-12-14")["counts_as_origin"]
        assert previous_trading_day("2026-12-14").isoformat() == "2026-12-11"
        assert previous_trading_day("2026-12-28").isoformat() == "2026-12-24"
        # 休市日拒寫；起始日前交易日只准 test 且不計數
        for origin in ("2026-12-12", "2026-12-25"):
            try: append_prediction(path, dict(base, forecast_origin=origin)); assert False
            except ValueError: pass
        t = append_prediction(path, dict(base, forecast_origin="2026-12-11",
            feature_available_at="2026-12-11T07:00+08:00",
            prediction_generated_at="2026-12-11T08:10+08:00"))
        assert t["record_status"] == "test" and not t["counts_as_origin"]
        # 舊列（無分類欄位、週六）+ annotation 排除：weekly 不計
        legacy = dict(base, forecast_origin="2026-12-12")
        for k in ("record_status", "is_trading_day", "counts_as_origin"):
            legacy.pop(k, None)
        _append(path, {"kind": "prediction", **legacy})
        _append(path, {"kind": "annotation", "forecast_origin": "2026-12-12",
                       "record_status": "test", "exclude_from_origins": True,
                       "notes": "self-test"})
        s = weekly_summary(path)
        assert s["origins"] == 1 and s["excluded_records"] == 2, s
        assert s["excluded_origins"] == ["2026-12-11", "2026-12-12"], s
    print("SELF-TEST PASSED: lock/lookahead/actual/weekly/gap/trading-day/test-exclusion")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--weekly", nargs="?", const="shadow/records/shadow_daily.jsonl")
    a = ap.parse_args()
    if a.self_test: self_test()
    elif a.weekly: print(json.dumps(weekly_summary(Path(a.weekly)), ensure_ascii=False, indent=2))
    else: ap.print_help(); sys.exit(2)
