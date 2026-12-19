#!/usr/bin/env python3
"""L4 分析師簡報每日計分自動化（2026-12-19，Claude 子代理寫、Muse 驗證）。

邊界：唯讀原始紀錄；不 merge/部署/寫 Supabase/切模型/回填。
重用 analyst/score_analyst.py 的計分定義（方向/區間/中樞 vs naive），
本檔只加三件事：
1. 每日自動化入口：讀 records + actuals -> 計分 -> 冪等 append-only ledger
   （同 origin 已存在且內容雜湊相同則跳過；內容不同則報衝突、絕不覆寫）。
2. 名目覆蓋率登記（藍 2026-12-19 批准，2026-12-21 生效）：簡報區間
   明示「70% 區間」；生效日（含）之後的 origin 才進覆蓋判定與熔斷；
   生效日之前的 4 筆（2026-12-15~18，方向 3/4、區間 0/4）只作描述、
   不回套、不計連續未命中/連錯。登記定版文件：
   analyst/analyst-nominal-coverage-registration-2026-12-19.md。
3. 熔斷判準（已生效）：純函數評估，觸發即自動降級顯示
   （區間標「未校準」/方向標「熔斷中」、部位上限降至 0.25 以下）；
   熔斷只降級顯示，不刪紀錄、不改模型、不回填。

熔斷判準（事先凍結，改判準須新登記、不得回頭套舊樣本）：
- interval_consecutive_miss >= 5（僅計名目生效後 origin；名目 70% 下
  連續 5 次未命中機率 0.3^5=0.24%，誤報率低）
- direction_consecutive_miss >= 5，或最近 20 筆 decided 命中 <= 7（35%）
- central_mae_vs_naive_ratio_rolling30 > 1.10（n>=30 才評估）
- completeness: pending origin 數 > 2（應計分卻無實際值，管線熔斷）
恢復：觸發後連續 10 筆新樣本回到判準內，且經藍確認，才解除降級顯示。
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE / "analyst"):  # repo 佈局 analyst/ 與本地根目錄佈局皆可
    if (_p / "score_analyst.py").exists():
        sys.path.insert(0, str(_p)); break
import score_analyst as sa  # noqa: E402

# --- 登記定版（藍 2026-12-19 批准；2026-12-21 週一起生效，部署未批） ---
REGISTRATION = {
    "status": "effective",
    "approved_by": "藍",
    "approved_on": "2026-12-19",
    "nominal_coverage": 0.70,
    "nominal_label": "70% 區間",
    "nominal_effective_from": "2026-12-21",
    "circuit_breakers": {
        "interval_consecutive_miss": 5,
        "direction_consecutive_miss": 5,
        "direction_rolling_n": 20,
        "direction_rolling_min_hits": 8,   # <=7 觸發
        "central_ratio_rolling_n": 30,
        "central_ratio_max": 1.10,
        "max_pending": 2,
    },
}

def _consec_tail(rows, pred):
    c = 0
    for r in reversed(rows):
        if pred(r): c += 1
        else: break
    return c

def evaluate_circuit_breakers(rows, pending, reg=REGISTRATION):
    """rows: score_analyst rows（依 origin 排序）。回傳 shadow 熔斷狀態。"""
    cb = reg["circuit_breakers"]; eff = reg["nominal_effective_from"]
    triggered = []
    # 區間熔斷只計名目生效後樣本；未生效 -> 不評估（n_eligible=0）
    eligible = [r for r in rows if eff and r["origin_date"] >= eff]
    consec_interval = _consec_tail(eligible, lambda r: not r["range_covered"])
    if eligible and consec_interval >= cb["interval_consecutive_miss"]:
        triggered.append("interval_consecutive_miss")
    # 方向/滾動/中樞熔斷同樣只計生效後樣本（舊 4 筆不回套）
    decided = [r for r in eligible if r["direction_result"] in ("hit", "miss")]
    consec_dir = _consec_tail(decided, lambda r: r["direction_result"] == "miss")
    if consec_dir >= cb["direction_consecutive_miss"]:
        triggered.append("direction_consecutive_miss")
    roll = decided[-cb["direction_rolling_n"]:]
    roll_hits = sum(r["direction_result"] == "hit" for r in roll)
    if len(roll) == cb["direction_rolling_n"] and roll_hits < cb["direction_rolling_min_hits"]:
        triggered.append("direction_rolling20_low_hits")
    ratio = None
    if len(eligible) >= cb["central_ratio_rolling_n"]:
        w = eligible[-cb["central_ratio_rolling_n"]:]
        mae = sum(abs(r["central_error_pp"]) for r in w) / len(w)
        naive = sum(abs(r["naive_error_pp"]) for r in w) / len(w)
        ratio = mae / naive if naive else None
        if ratio is not None and ratio > cb["central_ratio_max"]:
            triggered.append("central_mae_vs_naive_rolling30")
    if len(pending) > cb["max_pending"]:
        triggered.append("pipeline_pending_excess")
    return {
        "registration_status": reg["status"],
        "nominal_coverage": reg["nominal_coverage"],
        "nominal_label": reg.get("nominal_label", "70% 區間"),
        "nominal_effective_from": eff,
        "interval_eligible_n": len(eligible),
        "interval_consecutive_miss_eligible": consec_interval,
        "direction_consecutive_miss": consec_dir,
        "direction_rolling20_hits": roll_hits if len(roll) == 20 else None,
        "central_ratio_rolling30": ratio,
        "pending_n": len(pending),
        "triggered": triggered,
        "triggered_shadow": triggered,  # 相容舊鍵名；已生效，非 shadow
        "action": ("downgrade_display" if triggered else "none") if eff else
                  "none_not_effective",
    }


def actual_from_quote(quote):
    """Fugle IX0001 quote -> actuals 條目；未收盤/缺欄回 None（不假造）。"""
    q = quote.get("data", quote) if isinstance(quote, dict) else {}
    if not q.get("isClose") or not q.get("date") or not q.get("closePrice") \
            or not q.get("previousClose"):
        return None
    return {q["date"]: {"close": float(q["closePrice"]),
            "return_pct": round((float(q["closePrice"]) / float(q["previousClose"]) - 1) * 100, 4),
            "source": "Fugle IX0001 close"}}

def fetch_quote(helper_path=None):
    """本地走 Fugle connector helper（憑證不進程式）；Actions 走 poller 同款 env key 時用 --quote-json 餵入。"""
    out = subprocess.run([sys.executable, str(helper_path), "stock-quote", "IX0001"],
                         capture_output=True, text=True, timeout=60, check=True)
    return json.loads(out.stdout)

def ledger_append(ledger_path: Path, rows):
    """冪等 append：同 origin 同雜湊跳過；同 origin 不同雜湊報衝突不覆寫。"""
    existing = {}
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line); existing[e["origin_date"]] = e["row_hash"]
    added, skipped, conflicts = [], [], []
    with ledger_path.open("a", encoding="utf-8") as fh:
        for r in rows:
            h = hashlib.sha256(json.dumps(r, sort_keys=True, ensure_ascii=False)
                                 .encode()).hexdigest()[:16]
            if r["origin_date"] in existing:
                (skipped if existing[r["origin_date"]] == h else conflicts).append(r["origin_date"])
                continue
            fh.write(json.dumps({"origin_date": r["origin_date"], "row_hash": h, "row": r},
                                ensure_ascii=False) + "\n")
            added.append(r["origin_date"])
    return {"added": added, "skipped_idempotent": skipped, "conflicts_not_overwritten": conflicts}

def run(records_path, actuals, ledger_path=None, reg=REGISTRATION):
    result = sa.score(Path(records_path), actuals)
    result["circuit_breakers"] = evaluate_circuit_breakers(
        result["rows"], result["pending_no_actual"], reg)
    result["registration"] = reg
    if ledger_path:
        result["ledger"] = ledger_append(Path(ledger_path), result["rows"])
    return result

def main(argv=None):
    ap = argparse.ArgumentParser(description="L4 analyst daily scoring automation")
    ap.add_argument("--records", type=Path, default=sa.DEFAULT_RECORDS)
    ap.add_argument("--actuals", type=Path, default=None)
    ap.add_argument("--quote-json", type=Path, default=None,
                    help="Fugle IX0001 quote JSON（收盤後補當日 actual）")
    ap.add_argument("--fugle-helper", type=Path, default=None,
                    help="本地 Fugle connector helper 路徑，抓當日收盤補 actual")
    ap.add_argument("--ledger", type=Path, default=None, help="append-only ledger jsonl（冪等）")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--md-out", type=Path, default=None)
    a = ap.parse_args(argv)
    actuals = dict(sa.KNOWN_ACTUALS)
    if a.actuals: actuals.update(json.loads(a.actuals.read_text(encoding="utf-8")))
    quote = None
    if a.quote_json: quote = json.loads(a.quote_json.read_text(encoding="utf-8"))
    elif a.fugle_helper: quote = fetch_quote(a.fugle_helper)
    if quote is not None:
        got = actual_from_quote(quote)
        if got: actuals.update(got)
    res = run(a.records, actuals, a.ledger)
    md = sa.render_md(res)
    cb = res["circuit_breakers"]
    md += (f"\n## L4 熔斷（登記已生效：{cb['nominal_label']}，生效日 {cb['nominal_effective_from']}）\n\n"
           f"- 生效後 eligible n={cb['interval_eligible_n']}（2026-12-15~18 舊 4 筆不回套）；"
           f"區間連續未中（尾端）：{cb['interval_consecutive_miss_eligible']}\n"
           f"- 方向連續 miss（尾端）：{cb['direction_consecutive_miss']}；"
           f"pending：{cb['pending_n']}；觸發：{cb['triggered'] or '無'}；"
           f"動作：{cb['action']}"
           f"{'（自動降級：區間標未校準/方向標熔斷中、部位上限≤0.25）' if cb['action']=='downgrade_display' else ''}\n")
    print(md)
    if a.json_out: a.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.md_out: a.md_out.write_text(md, encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
