#!/usr/bin/env python3
"""L1 盤中失效 shadow 對帳 harness（Claude 子代理寫，Muse 驗證，2026-12-19）。

用途：把 intraday_invalidation.py 的每 5 分鐘判定落成 shadow 列格式，
並在收盤後計分「觸發後剩餘段」是否真的較差——這是失效旗標能不能給藍用
的直接證據。登記定版見 shadow/intraday-invalidation-shadow-registration-2026-12-19.md
（藍 2026-12-19 批准，2026-12-21 生效；只記錄、不否決、不上畫面）。

凍結口徑（改口徑 = 重新登記，不得邊跑邊改）：
  - 計分單位 = origin × group 的「首次有效觸發事件」，不是每一列
    （5 分鐘列高度自相關，逐列計分會灌水 n）。
  - 有效觸發：alignment_status == "invalidated"（stale / no_edge 列的
    條件只供對帳、不算觸發）；gap_retracement 只有 gap_source == "open"
    時算正式觸發，extreme_proxy 代理口徑只列 provisional、不進主判準。
  - 觸發後剩餘段報酬 = close / 首次觸發價 − 1（乘法口徑）；
    同向剩餘 = direction × 剩餘段。延續 = 同向剩餘 > 0。
  - 假觸發 = 觸發後剩餘段同向（>0）且收盤仍在昨收同向側。
  - 對照組 = 同 origin×group 全日未觸發者，以 09:05 檢查點
    （第一列 ts >= 09:05）價格起算剩餘段；無檢查點列者不進對照。
  - 主判準（已登記凍結）：累積 >= 60 交易日且首次觸發事件
    >= 30（五組 pooled；同日五組相關，另報 origin 叢集 bootstrap）後，
    觸發組平均同向剩餘比對照組低 >= 0.20pp 且 origin 叢集 bootstrap
    95% CI（觸發−對照）上界 < 0，才判旗標有區分力（GO）；
    否則 NO-GO，旗標只作呈現警示、不得否決盤前訊號。
  - 文案禁令：失效只是「勿依原方向追價／加碼」的風險旗標，
    絕不寫成反向操作建議（本地回測：overshoot 觸發後剩餘段平均
    仍同向 +0.491%，n=161）。

只用標準函式庫。無網路、無寫檔（CLI 只印 stdout / --out 指定檔）。
不 merge、不部署、不回填歷史 shadow。
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from datetime import datetime, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from intraday_invalidation import (  # noqa: E402
    CODE_GAP_RETRACE,
    DEFAULT_CONFIG,
    InvalidationConfig,
    evaluate_invalidation,
)

SCHEMA = "intraday-invalidation-shadow/1"
SESSION_START = time(9, 0)
SESSION_END = time(13, 30)
CONTROL_CHECKPOINT = time(9, 5)
GROUPS = ("A", "B", "C", "D", "E")

# 登記定版（藍 2026-12-19 批准，2026-12-21 週一起生效；部署未批）
REGISTRATION = {
    "status": "effective",
    "approved_by": "藍",
    "approved_on": "2026-12-19",
    "effective_from": "2026-12-21",
    "mode": "record_only",        # 只記錄
    "veto_premarket_signal": False,  # 不否決盤前訊號
    "display_on_dashboard": False,   # 不上畫面
    "poll_interval_min": 5,
    "groups": list(GROUPS),
}

# 主判準（登記凍結值；改判準 = 重新登記）
CRITERIA = {
    "min_trading_days": 60,
    "min_trigger_events": 30,
    "min_mean_gap_pp": 0.20,        # 觸發組同向剩餘須比對照低至少此 pp
    "bootstrap_resamples": 2000,
    "bootstrap_seed": 20261219,
    "false_trigger_circuit_breaker_rate": 0.60,  # >=30 事件後假觸發率 >60% 提前降級呈現
}


def user_message(status: str, triggered_codes: list[str]) -> str:
    """給人看的一句話。禁反向操作字眼（測試鎖定）。"""
    if status == "invalidated":
        return "原論點失效風險：勿依原方向追價／加碼，先等收盤確認"
    if status == "aligned":
        return "盤中與盤前方向同向，失效條件未觸發"
    if status == "against":
        return "盤中已在昨收逆向側但未達失效門檻，勿依原方向加碼"
    if status == "flat":
        return "現價在昨收附近，方向未明"
    if status == "no_edge":
        return "盤前預測幅度太小，不判失效"
    if status == "stale":
        return "行情資料過舊，本版判定不可依"
    return f"狀態 {status}"


def effective_triggered_codes(result_dict: dict) -> list[str]:
    """正式觸發碼：gap 代理口徑（extreme_proxy）不算正式觸發。"""
    codes = list(result_dict.get("triggered_codes") or [])
    if result_dict.get("gap_source") != "open" and CODE_GAP_RETRACE in codes:
        codes.remove(CODE_GAP_RETRACE)
    return codes


def make_shadow_row(*, origin: str, group: str, ts: str, pred_return: float,
                    prev_close: float, price: float,
                    open_price=None, high_price=None, low_price=None,
                    data_age_sec=None,
                    cfg: InvalidationConfig = DEFAULT_CONFIG) -> dict:
    """一版 5 分鐘判定 -> shadow 列（JSON 可序列化、config 回顯供對帳）。"""
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}: {group!r}")
    now = 1_000_000.0
    source_ts = now - data_age_sec if data_age_sec is not None else None
    r = evaluate_invalidation(
        pred_return, prev_close, price, open_price=open_price,
        high_price=high_price, low_price=low_price,
        source_ts=source_ts, now=now if source_ts is not None else None, cfg=cfg)
    d = r.to_dict()
    eff = effective_triggered_codes(d)
    provisional = [c for c in d["triggered_codes"] if c not in eff]
    return {
        "schema": SCHEMA,
        "kind": "intraday_invalidation",
        "registration_status": REGISTRATION["status"],
        "registration_effective_from": REGISTRATION["effective_from"],
        "record_only": True,
        "forecast_origin": origin,
        "group": group,
        "ts": ts,
        "pred_return": pred_return,
        "prev_close": prev_close,
        "price": price,
        "open_price": open_price,
        "high_price": high_price,
        "low_price": low_price,
        "data_age_sec": data_age_sec,
        "direction": d["direction"],
        "alignment_status": d["alignment_status"],
        "invalidated": bool(eff) and d["alignment_status"] == "invalidated",
        "triggered_codes": eff,
        "provisional_codes": provisional,
        "ever_touched_codes": d["ever_touched_codes"],
        "gap_source": d["gap_source"],
        "gap_retracement": d["gap_retracement"],
        "remaining_space": d["remaining_space"],
        "aligned_remaining": d["aligned_remaining"],
        "realized_return": d["realized_return"],
        "user_message": user_message(
            "invalidated" if eff and d["alignment_status"] == "invalidated"
            else d["alignment_status"], eff),
        "config": {
            "min_pred_edge": cfg.min_pred_edge,
            "round_step": cfg.round_step,
            "gap_retrace_threshold": cfg.gap_retrace_threshold,
            "min_gap_for_retrace": cfg.min_gap_for_retrace,
            "flip_buffer": cfg.flip_buffer,
            "stale_after_sec": cfg.stale_after_sec,
        },
        "warnings": d["warnings"],
    }


def _ts_time(ts: str) -> time:
    return datetime.fromisoformat(ts).time()


def _mean(xs):
    return statistics.fmean(xs) if xs else None


def score_snapshots(rows: list[dict], closes: dict[str, float]) -> dict:
    """計分：rows 為 make_shadow_row 產出的列；closes = {origin: 收盤價}。

    缺收盤價的 origin 列 pending、不計分（不假造）。重複
    (origin, group, ts) 只取第一列並警告。盤外列（<09:00 或 >13:30）
    排除並計數。stale/no_edge 列不觸發、也不作對照檢查點。
    """
    warnings: list[str] = []
    seen: set = set()
    by_key: dict[tuple, list[dict]] = defaultdict(list)
    excluded = {"duplicate": 0, "out_of_session": 0, "stale_or_no_edge": 0}
    for row in rows:
        key = (row["forecast_origin"], row["group"], row["ts"])
        if key in seen:
            excluded["duplicate"] += 1
            continue
        seen.add(key)
        t = _ts_time(row["ts"])
        if t < SESSION_START or t > SESSION_END:
            excluded["out_of_session"] += 1
            continue
        by_key[(row["forecast_origin"], row["group"])].append(row)

    events, controls, pending = [], [], []
    for (origin, group), rs in sorted(by_key.items()):
        rs.sort(key=lambda r: r["ts"])
        close = closes.get(origin)
        if close is None or close <= 0:
            pending.append({"origin": origin, "group": group,
                            "reason": "缺收盤價，未計分"})
            continue
        usable = [r for r in rs
                  if r["alignment_status"] not in ("stale", "no_edge")]
        excluded["stale_or_no_edge"] += len(rs) - len(usable)
        if not usable:
            pending.append({"origin": origin, "group": group,
                            "reason": "全日 stale/no_edge，無可用列"})
            continue
        direction = usable[0]["direction"]
        prev_close = usable[0]["prev_close"]
        first = next((r for r in usable if r["invalidated"]), None)
        if first is not None:
            rest = close / first["price"] - 1.0
            aligned_rest = direction * rest
            close_aligned = direction * (close / prev_close - 1.0) > 0
            events.append({
                "origin": origin, "group": group,
                "first_trigger_ts": first["ts"],
                "trigger_price": first["price"],
                "triggered_codes": first["triggered_codes"],
                "provisional_codes": first.get("provisional_codes", []),
                "direction": direction, "close": close,
                "remaining_ret": rest,
                "aligned_remaining_ret": aligned_rest,
                "continuation": aligned_rest > 0,
                "false_trigger": bool(aligned_rest > 0 and close_aligned),
                "close_aligned": close_aligned,
            })
        else:
            ckpt = next((r for r in usable
                         if _ts_time(r["ts"]) >= CONTROL_CHECKPOINT), None)
            if ckpt is None:
                pending.append({"origin": origin, "group": group,
                                "reason": "未觸發且無 09:05 後檢查點列"})
                continue
            rest = close / ckpt["price"] - 1.0
            controls.append({
                "origin": origin, "group": group,
                "checkpoint_ts": ckpt["ts"], "checkpoint_price": ckpt["price"],
                "direction": direction, "close": close,
                "remaining_ret": rest,
                "aligned_remaining_ret": direction * rest,
                "continuation": direction * rest > 0,
            })

    def agg(items, extra=()):
        out = {
            "n": len(items),
            "mean_aligned_remaining_pp": (
                None if not items else
                round(100 * _mean([i["aligned_remaining_ret"] for i in items]), 4)),
            "continuation_rate": (
                None if not items else
                round(_mean([1.0 if i["continuation"] else 0.0 for i in items]), 4)),
        }
        for k in extra:
            out[k] = (None if not items else
                      round(_mean([1.0 if i[k] else 0.0 for i in items]), 4))
        return out

    by_code = {}
    for code in sorted({c for e in events for c in e["triggered_codes"]}):
        by_code[code] = agg([e for e in events if code in e["triggered_codes"]],
                            extra=("false_trigger",))
    by_group = {g: {"triggered": agg([e for e in events if e["group"] == g],
                                      extra=("false_trigger",)),
                    "control": agg([c for c in controls if c["group"] == g])}
                for g in GROUPS}
    origins = sorted({o for o, _ in by_key})
    return {
        "schema": SCHEMA,
        "criteria": CRITERIA,
        "trading_days": len(origins),
        "origins": origins,
        "triggered": agg(events, extra=("false_trigger",)),
        "control": agg(controls),
        "by_code": by_code,
        "by_group": by_group,
        "events": events,
        "controls": controls,
        "pending": pending,
        "excluded_rows": excluded,
        "warnings": warnings,
        "verdict": _verdict(events, controls, len(origins)),
    }


def _cluster_bootstrap_gap(events, controls):
    """origin 叢集 bootstrap：重抽 origin（同日五組一起抽），
    回傳 (觸發−對照) 平均同向剩餘 pp 的 95% CI。樣本不足回 None。"""
    origins = sorted({e["origin"] for e in events} |
                     {c["origin"] for c in controls})
    if len(origins) < 5 or not events or not controls:
        return None
    ev_by = {o: [e["aligned_remaining_ret"] for e in events if e["origin"] == o]
             for o in origins}
    ct_by = {o: [c["aligned_remaining_ret"] for c in controls if c["origin"] == o]
             for o in origins}
    rng = random.Random(CRITERIA["bootstrap_seed"])
    gaps = []
    for _ in range(CRITERIA["bootstrap_resamples"]):
        ev, ct = [], []
        for _ in origins:
            o = rng.choice(origins)
            ev += ev_by[o]
            ct += ct_by[o]
        if ev and ct:
            gaps.append(100 * (_mean(ev) - _mean(ct)))
    if not gaps:
        return None
    gaps.sort()
    return [round(gaps[int(0.025 * len(gaps))], 4),
            round(gaps[min(len(gaps) - 1, int(0.975 * len(gaps)))], 4)]


def _verdict(events, controls, trading_days):
    """照登記判準自動判定；樣本未達門檻一律 INSUFFICIENT，不下結論。
    例外熔斷：首次觸發事件 >=30 且假觸發率 >60% 時提前降級呈現，不等 60 日。"""
    if len(events) >= CRITERIA["min_trigger_events"] and events:
        ftr = _mean([1.0 if e["false_trigger"] else 0.0 for e in events])
        if ftr > CRITERIA["false_trigger_circuit_breaker_rate"]:
            return {"status": "CIRCUIT_BREAKER_DOWNGRADE",
                    "false_trigger_rate": round(ftr, 4),
                    "trigger_events": len(events),
                    "reason": "假觸發率 >60%（>=30 事件），提前降級呈現："
                              "只顯示狀態、不顯示失效字眼（登記熔斷）"}
    if trading_days < CRITERIA["min_trading_days"] or \
            len(events) < CRITERIA["min_trigger_events"]:
        return {"status": "INSUFFICIENT",
                "reason": f"交易日 {trading_days}/{CRITERIA['min_trading_days']}、"
                          f"觸發事件 {len(events)}/{CRITERIA['min_trigger_events']}，"
                          "未達登記門檻，不判旗標有效性"}
    if not controls:
        return {"status": "INSUFFICIENT", "reason": "無對照組"}
    gap_pp = 100 * (_mean([e["aligned_remaining_ret"] for e in events]) -
                    _mean([c["aligned_remaining_ret"] for c in controls]))
    ci = _cluster_bootstrap_gap(events, controls)
    go = gap_pp <= -CRITERIA["min_mean_gap_pp"] and ci is not None and ci[1] < 0
    return {"status": "GO" if go else "NO-GO",
            "mean_gap_pp": round(gap_pp, 4), "cluster_bootstrap_ci95_pp": ci,
            "reason": "觸發組同向剩餘顯著低於對照" if go else
                      "未達事先凍結判準，旗標只作警示"}


def replay_2026_12_18(pred_by_group: dict[str, float]) -> list[dict]:
    """12/18 開高走低重播：昨收 38,267.23、高 39,409.04、低 38,131.29、
    13:09 檢查價 38,397.86（+0.34%）；無開盤價紀錄，gap 走極值代理
    （provisional），正式觸發靠 round_number_lost。"""
    return [make_shadow_row(
        origin="2026-12-18", group=g, ts="2026-12-18T13:09:00+08:00",
        pred_return=pred, prev_close=38267.23, price=38397.86,
        open_price=None, high_price=39409.04, low_price=38131.29)
        for g, pred in sorted(pred_by_group.items())]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="盤中失效 shadow 對帳（唯讀計分）")
    ap.add_argument("--rows", help="shadow 列 JSONL（make_shadow_row 格式）")
    ap.add_argument("--closes", help='收盤價 JSON：{"2026-12-18": 38397.86}')
    ap.add_argument("--out", help="計分 JSON 輸出路徑（預設印 stdout）")
    args = ap.parse_args(argv)
    if not args.rows or not args.closes:
        ap.error("--rows 與 --closes 皆必填")
    rows = [json.loads(l) for l in Path(args.rows).read_text(
        encoding="utf-8").splitlines() if l.strip()]
    closes = {k: float(v) for k, v in json.loads(
        Path(args.closes).read_text(encoding="utf-8")).items()}
    result = score_snapshots(rows, closes)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
