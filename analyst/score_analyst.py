#!/usr/bin/env python3
"""分析師簡報計分器（唯讀、append-only 紀錄對照實際收盤）。

輸入
----
- analyst/records/analyst_daily.jsonl：只計 status == "analyst_judgment"
  的紀錄；同一 origin_date 若有多筆 judgment，取**第一筆**（盤前鎖定版），
  後續筆只標記 duplicate，不覆寫、不回填。status != analyst_judgment
  （如 evidence-layer 測試筆）一律排除並列出。
- 實際收盤：--actuals JSON（{"YYYY-MM-DD": {"close": x, "return_pct": y,
  "source": "..."}}）覆寫；未給時用內建 KNOWN_ACTUALS（2026-12-15~18，
  來源為已知紀錄／Fugle 盤中核對，見 analyst-scorer-2026-12-19.md）。
  沒有實際值的 origin 列為 pending，不計分、不猜。

計分定義（事先寫死，改定義須新登記、不得回頭套舊樣本）
------------------------------------------------------
- 方向：direction 文字含「偏多」=+1、「偏空」=-1、其餘（震盪/中性）=0；
  並與中樞相對 base_close 的符號交叉核對，不一致標記 direction_central_mismatch。
  命中 = sign(實際報酬) == 方向符號；|實際報酬| < 0.05pp 視為 flat，
  方向計 inconclusive（不進命中率分母，另列）。
- 區間覆蓋：analyst_range[0] <= 實際收盤 <= analyst_range[1]。
  簡報未宣告名目覆蓋率（如 70% 區間），故覆蓋率只作描述，
  不宣稱校準好壞；同時報區間寬度（% of base）與破區間距離（點、% of base）。
- 中樞誤差：實際收盤 - analyst_central（點）；換算 pp = 誤差點 / base_close * 100，
  等於「實際報酬 - 中樞隱含報酬」。報 MAE / bias（帶號平均）/ RMSE，
  並與 naive 基準（預測 0%、中樞 = base_close）同口徑 MAE 對照。
- 非強訊號／降級適當性（描述性，非因果）：direction 含「非強訊號」或
  position_size_mult_max < 1 視為降級。逐日報：實際 |報酬| 是否 >= 1.5%
  （gap flag 門檻，事先登記值）、方向是否錯、區間是否破——三者任一成立
  即「事後看降級與實現風險一致」；另報方向帶號報酬（方向符號 x 實際報酬）、
  部位上限縮放後報酬（x size_mult）與放棄／避開的幅度
  （(1-size) x 帶號報酬，正=放棄獲利、負=避開損失）。
  若樣本中沒有強訊號日，降級的鑑別力（sensitivity/specificity）不可估，
  明示 undefined，不以「全降級且多事」宣稱降級規則有效。
- 不計分項目（無資料不假造）：開盤 gap flag、失效條件觸發、盤中路徑——
  需要開盤價／廣度／匯率序列，本計分器不推測。

輸出：stdout 摘要；--json-out / --md-out 寫檔（皆為新檔，不改原始紀錄）。
邊界：不 merge、不部署、不寫 Supabase、不切模型、不回填。
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_RECORDS = HERE / "records" / "analyst_daily.jsonl"

FLAT_BAND_PP = 0.05          # |實際報酬| < 0.05pp 視為 flat（方向 inconclusive）
LARGE_MOVE_PP = 1.5          # gap flag 事先登記門檻：|報酬| >= 1.5% 為大波動日

# 已知實際收盤（任務交辦值；來源：已知紀錄／Fugle 盤中核對。
# 12/18 盤中 13:09 曾記 38,397.86（+0.34%），收盤定案 38,437.38（+0.44%），
# 兩者不矛盾：前者為盤中值。正式累積計分應改以證交所官方收盤為準並註明來源。）
KNOWN_ACTUALS = {
    "2026-12-15": {"close": 36102.06, "return_pct": -2.50,
                   "source": "已知紀錄/Fugle"},
    "2026-12-16": {"close": 36866.52, "return_pct": 2.12,
                   "source": "已知紀錄/Fugle"},
    "2026-12-17": {"close": 38267.23, "return_pct": 3.80,
                   "source": "已知紀錄/Fugle"},
    "2026-12-18": {"close": 38437.38, "return_pct": 0.44,
                   "source": "已知紀錄/Fugle"},
}


def direction_sign(text: str | None) -> int:
    if not text:
        return 0
    if "偏多" in text:
        return 1
    if "偏空" in text:
        return -1
    return 0


def is_downgraded(rec: dict) -> bool:
    text = rec.get("direction") or ""
    size = rec.get("position_size_mult_max")
    return ("非強訊號" in text) or (size is not None and size < 1)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, ctr - half), min(1.0, ctr + half))


def load_records(path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """回傳 (計分候選 judgment 第一筆/日, 排除筆, 重複 judgment 筆)。"""
    chosen: dict[str, dict] = {}
    excluded, duplicates = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("status") != "analyst_judgment":
            excluded.append({"origin_date": rec.get("origin_date"),
                             "status": rec.get("status"),
                             "generated_at": rec.get("generated_at")})
            continue
        origin = rec["origin_date"]
        if origin in chosen:
            duplicates.append({"origin_date": origin,
                               "generated_at": rec.get("generated_at"),
                               "kept_generated_at": chosen[origin].get("generated_at")})
            continue
        chosen[origin] = rec
    return [chosen[k] for k in sorted(chosen)], excluded, duplicates


def score_one(rec: dict, actual: dict) -> dict:
    base = float(rec["base_close"])
    lo, hi = (float(x) for x in rec["analyst_range"])
    central = float(rec["analyst_central"])
    close = float(actual["close"])
    # 實際報酬以收盤/base 重算為準；交辦 return_pct 只作交叉核對（四捨五入差 <0.01pp 正常）
    actual_pct = (close / base - 1) * 100
    central_pct = (central / base - 1) * 100
    sign = direction_sign(rec.get("direction"))
    central_sign = (central > base) - (central < base)
    flat = abs(actual_pct) < FLAT_BAND_PP
    if flat or sign == 0:
        direction_result = "inconclusive"
    elif (actual_pct > 0) == (sign > 0):
        direction_result = "hit"
    else:
        direction_result = "miss"
    covered = lo <= close <= hi
    breach_pts = max(lo - close, close - hi, 0.0)
    breach_side = None if covered else ("below" if close < lo else "above")
    size = rec.get("position_size_mult_max")
    size = float(size) if size is not None else 1.0
    signed_pct = sign * actual_pct
    downgraded = is_downgraded(rec)
    large_move = abs(actual_pct) >= LARGE_MOVE_PP
    risk_realized = large_move or direction_result == "miss" or not covered
    return {
        "origin_date": rec["origin_date"],
        "generated_at": rec.get("generated_at"),
        "direction": rec.get("direction"),
        "direction_sign": sign,
        "direction_central_mismatch": sign != 0 and central_sign != 0 and sign != central_sign,
        "credibility": rec.get("credibility"),
        "downgraded_non_strong": downgraded,
        "position_size_mult_max": size,
        "base_close": base,
        "range": [lo, hi],
        "range_width_pct_of_base": (hi - lo) / base * 100,
        "central": central,
        "central_implied_pct": central_pct,
        "actual_close": close,
        "actual_return_pct": actual_pct,
        "actual_return_pct_reported": actual.get("return_pct"),
        "actual_source": actual.get("source"),
        "direction_result": direction_result,
        "range_covered": covered,
        "breach_side": breach_side,
        "breach_pts": breach_pts,
        "breach_pct_of_base": breach_pts / base * 100,
        "central_error_pts": close - central,
        "central_error_pp": (close - central) / base * 100,
        "naive_error_pp": actual_pct,  # 預測 0% 的誤差 = 實際報酬本身
        "large_move_ge_1p5pct": large_move,
        "signed_return_pct": signed_pct,
        "size_scaled_signed_pct": size * signed_pct,
        "forgone_or_avoided_pp": (1 - size) * signed_pct,
        "downgrade_consistent_with_realized_risk": (risk_realized if downgraded else None),
        "composite": ("A_direction+cover" if direction_result == "hit" and covered else
                      "B_direction_only" if direction_result == "hit" else
                      "C_cover_only" if covered and direction_result == "miss" else
                      "D_neither" if direction_result == "miss" else "inconclusive"),
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    decided = [r for r in rows if r["direction_result"] in ("hit", "miss")]
    hits = sum(r["direction_result"] == "hit" for r in decided)
    covers = sum(r["range_covered"] for r in rows)
    errs_pp = [r["central_error_pp"] for r in rows]
    naive_pp = [r["naive_error_pp"] for r in rows]
    down = [r for r in rows if r["downgraded_non_strong"]]
    strong = [r for r in rows if not r["downgraded_non_strong"]]
    mae = statistics.fmean(abs(e) for e in errs_pp) if n else None
    naive_mae = statistics.fmean(abs(e) for e in naive_pp) if n else None
    return {
        "n_scored": n,
        "direction": {
            "hits": hits, "decided": len(decided),
            "inconclusive": n - len(decided),
            "hit_rate": hits / len(decided) if decided else None,
            "wilson95": wilson_ci(hits, len(decided)),
        },
        "range_coverage": {
            "covered": covers, "n": n,
            "coverage_rate": covers / n if n else None,
            "wilson95": wilson_ci(covers, n),
            "mean_width_pct_of_base": (statistics.fmean(
                r["range_width_pct_of_base"] for r in rows) if n else None),
            "mean_breach_pct_of_base": (statistics.fmean(
                r["breach_pct_of_base"] for r in rows) if n else None),
            "nominal_coverage_declared": False,
        },
        "central_error": {
            "mae_pts": statistics.fmean(abs(r["central_error_pts"]) for r in rows) if n else None,
            "mae_pp": mae,
            "bias_pp": statistics.fmean(errs_pp) if n else None,
            "rmse_pp": math.sqrt(statistics.fmean(e * e for e in errs_pp)) if n else None,
            "naive_mae_pp": naive_mae,
            "mae_vs_naive_ratio": (mae / naive_mae) if mae is not None and naive_mae else None,
        },
        "downgrade": {
            "n_downgraded": len(down), "n_strong": len(strong),
            "downgraded_days_risk_realized": sum(
                bool(r["downgrade_consistent_with_realized_risk"]) for r in down),
            "large_move_days": sum(r["large_move_ge_1p5pct"] for r in rows),
            "mean_signed_return_pct": (statistics.fmean(
                r["signed_return_pct"] for r in rows) if n else None),
            "mean_size_scaled_signed_pct": (statistics.fmean(
                r["size_scaled_signed_pct"] for r in rows) if n else None),
            "sum_forgone_or_avoided_pp": (sum(
                r["forgone_or_avoided_pp"] for r in rows) if n else None),
            "discrimination_estimable": bool(down and strong),
        },
        "composite_counts": {g: sum(r["composite"].startswith(g) for r in rows)
                             for g in "ABCD"},
    }


def score(records_path: Path, actuals: dict) -> dict:
    records, excluded, duplicates = load_records(records_path)
    rows, pending = [], []
    for rec in records:
        actual = actuals.get(rec["origin_date"])
        if actual is None:
            pending.append(rec["origin_date"])
            continue
        rows.append(score_one(rec, actual))
    return {
        "records_path": str(records_path),
        "definitions": {"flat_band_pp": FLAT_BAND_PP, "large_move_pp": LARGE_MOVE_PP},
        "excluded_non_judgment": excluded,
        "duplicate_judgments_ignored": duplicates,
        "pending_no_actual": pending,
        "rows": rows,
        "summary": summarize(rows),
    }


def _fmt(x, nd=2, suffix=""):
    return "n/a" if x is None else f"{x:.{nd}f}{suffix}"


def _ci(ci):
    return "n/a" if ci is None else f"[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]"


def render_md(result: dict) -> str:
    s = result["summary"]
    lines = [
        "# 分析師簡報計分（score_analyst.py 自動產出）",
        "",
        f"- 紀錄檔：`{result['records_path']}`（只計 analyst_judgment 第一筆/日；"
        f"排除非 judgment {len(result['excluded_non_judgment'])} 筆、"
        f"重複 judgment {len(result['duplicate_judgments_ignored'])} 筆、"
        f"待實際值 {len(result['pending_no_actual'])} 筆）",
        f"- 已計分 n = {s['n_scored']}。n 小時所有比率只作描述，不作結論。",
        "",
        "| origin | 方向 | 區間 | 中樞(隱含%) | 實際收盤(報酬%) | 方向 | 覆蓋 | 破區間 | 中樞誤差(pp) | 部位上限 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        breach = "—" if r["range_covered"] else (
            f"{'下' if r['breach_side']=='below' else '上'}破 {r['breach_pts']:.2f} 點"
            f"（{r['breach_pct_of_base']:.2f}%）")
        lines.append(
            f"| {r['origin_date']} | {r['direction']} | "
            f"{r['range'][0]:,.0f}–{r['range'][1]:,.0f} | "
            f"{r['central']:,.0f}（{r['central_implied_pct']:+.2f}%） | "
            f"{r['actual_close']:,.2f}（{r['actual_return_pct']:+.2f}%） | "
            f"{r['direction_result']} | {'是' if r['range_covered'] else '否'} | "
            f"{breach} | {r['central_error_pp']:+.2f} | {r['position_size_mult_max']} |")
    d, c, e, g = s["direction"], s["range_coverage"], s["central_error"], s["downgrade"]
    lines += [
        "",
        "## 彙總",
        "",
        f"- 方向命中：{d['hits']}/{d['decided']} = {_fmt((d['hit_rate'] or 0)*100,1,'%')}"
        f"（Wilson 95% CI {_ci(d['wilson95'])}；inconclusive {d['inconclusive']} 筆）",
        f"- 區間覆蓋：{c['covered']}/{c['n']} = {_fmt((c['coverage_rate'] or 0)*100,1,'%')}"
        f"（Wilson 95% CI {_ci(c['wilson95'])}；平均寬度 {_fmt(c['mean_width_pct_of_base'])}% of base、"
        f"平均破區間距離 {_fmt(c['mean_breach_pct_of_base'])}% of base；"
        "簡報未宣告名目覆蓋率，覆蓋率不作校準結論）",
        f"- 中樞誤差：MAE {_fmt(e['mae_pts'],1)} 點 / {_fmt(e['mae_pp'])}pp、"
        f"bias {_fmt(e['bias_pp'])}pp、RMSE {_fmt(e['rmse_pp'])}pp；"
        f"naive（預測 0%）MAE {_fmt(e['naive_mae_pp'])}pp，"
        f"中樞/naive MAE 比 {_fmt(e['mae_vs_naive_ratio'],3)}（>1 表示輸給 naive）",
        f"- 降級（非強訊號）：{g['n_downgraded']} 天、強訊號 {g['n_strong']} 天；"
        f"降級日中實現風險（大波動/方向錯/破區間任一）"
        f"{g['downgraded_days_risk_realized']}/{g['n_downgraded']} 天；"
        f"大波動日（|報酬|>=1.5%）{g['large_move_days']}/{s['n_scored']} 天",
        f"- 方向帶號報酬平均 {_fmt(g['mean_signed_return_pct'])}%/日；"
        f"部位上限縮放後 {_fmt(g['mean_size_scaled_signed_pct'])}%/日；"
        f"累計放棄(+)/避開(-) {_fmt(g['sum_forgone_or_avoided_pp'])}pp（未複利、未扣成本）",
        f"- 降級鑑別力可估：{'是' if g['discrimination_estimable'] else '否（無強訊號對照組，undefined）'}",
        f"- 複合分級 A/B/C/D = {s['composite_counts']['A']}/{s['composite_counts']['B']}"
        f"/{s['composite_counts']['C']}/{s['composite_counts']['D']}"
        "（A 方向+覆蓋、B 只有方向、C 只有覆蓋、D 皆無）",
        "",
        "> 實際收盤來源見各列 actual_source（JSON 輸出）；報酬以收盤/base 重算，"
        "交辦 return_pct 僅交叉核對。開盤 gap flag／失效條件未計分（無開盤與盤中資料）。",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    ap.add_argument("--actuals", type=Path, default=None,
                    help="JSON 實際收盤檔，覆寫內建 KNOWN_ACTUALS")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--md-out", type=Path, default=None)
    args = ap.parse_args(argv)

    actuals = dict(KNOWN_ACTUALS)
    if args.actuals:
        actuals.update(json.loads(args.actuals.read_text(encoding="utf-8")))
    result = score(args.records, actuals)
    md = render_md(result)
    print(md)
    if args.json_out:
        args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        print(f"[json] {args.json_out}", file=sys.stderr)
    if args.md_out:
        args.md_out.write_text(md, encoding="utf-8")
        print(f"[md] {args.md_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
