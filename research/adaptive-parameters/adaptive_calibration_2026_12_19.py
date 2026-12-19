#!/usr/bin/env python3
"""自適應參數校準層驗證（Claude 子代理寫，Muse 驗證，2026-12-19）。

登記：adaptive-calibration-registration-2026-12-19.md（判準驗證前凍結）。
ŷ_t = a_t + b_t·pred_t；θ 以 EW-ridge（半衰期 60 日、先驗 (0,1) 強度
等效 120 筆）只用 s<t 已實現配對更新；b∈[0.5,1.5]、a∈±0.3%。
只用標準函式庫。無網路、不寫正式模型、不回填。
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
HALF_LIFE = 60.0
PRIOR_STRENGTH = 120.0
B_CLIP = (0.5, 1.5)
A_CLIP = (-0.003, 0.003)
BURN_IN = 120
COST = 0.00045


def adaptive_preds(preds, ys, half_life=HALF_LIFE, prior=PRIOR_STRENGTH,
                   bias_only=False):
    """回傳 (ŷ list, θ 軌跡 list)。θ_t 只用 s<t（防洩漏，測試鎖定）。"""
    lam = 0.5 ** (1.0 / half_life)
    # EW sufficient statistics for ridge toward prior (0,1):
    # minimize Σ w_s (y-a-b·p)^2 + prior·[a^2 + (b-1)^2]  (p 以原尺度計，
    # 先驗強度單位為等效觀測；b 先驗懲罰以 prior·Var_scale 近似見下)
    # 以正規方程累積：S = [[Σw, Σpw],[Σpw, Σp²w]] + diag(prior, prior·p2_scale)
    # p2_scale = 典型 pred² 量級 (0.01²=1e-4) 使 b 先驗等效 120 筆。
    p2_scale = 1e-4
    s00 = s01 = s11 = t0 = t1 = 0.0
    resid_ew = resid_w = 0.0  # bias-only 診斷：EW 平均 (y-p)
    out, thetas = [], []
    for t, p in enumerate(preds):
        a00, a01 = s00 + prior, s01
        a11 = s11 + prior * p2_scale
        rhs0, rhs1 = t0, t1 + prior * p2_scale * 1.0
        det = a00 * a11 - a01 * a01
        if det <= 0:
            a, b = 0.0, 1.0
        else:
            a = (rhs0 * a11 - rhs1 * a01) / det
            b = (a00 * rhs1 - a01 * rhs0) / det
        if bias_only:
            b = 1.0
            a = resid_ew / (resid_w + prior) if resid_w else 0.0
        a = min(max(a, A_CLIP[0]), A_CLIP[1])
        b = min(max(b, B_CLIP[0]), B_CLIP[1])
        out.append(a + b * p)
        thetas.append((a, b))
        # 更新統計量（y_t 只影響 t+1 之後）
        y = ys[t]
        s00, s01, s11 = s00 * lam + 1, s01 * lam + p, s11 * lam + p * p
        t0, t1 = t0 * lam + y, t1 * lam + p * y
        resid_ew, resid_w = resid_ew * lam + (y - p), resid_w * lam + 1
    return out, thetas


def mae(preds, ys):
    return statistics.fmean(abs(p - y) for p, y in zip(preds, ys))


def da(preds, ys):
    pairs = [(p, y) for p, y in zip(preds, ys) if p != 0 and y != 0]
    return statistics.fmean(1.0 if (p > 0) == (y > 0) else 0.0 for p, y in pairs)


def strong_net(preds, tradable, base_preds):
    """強訊號集合以 base |pred| 前 40% 固定（事先登記），sign(ŷ) 交易。"""
    thr = sorted(abs(p) for p in base_preds)[int(0.6 * len(base_preds))]
    vals = [(1 if p > 0 else -1) * tr - COST
            for p, tr, bp in zip(preds, tradable, base_preds) if abs(bp) >= thr]
    return statistics.fmean(vals), len(vals)


def block_bootstrap_ci(base, adapt, ys, block=20, reps=2000, seed=20261219):
    n = len(ys)
    diffs = [abs(b - y) - abs(a - y) for b, a, y in zip(base, adapt, ys)]
    base_mae = mae(base, ys)
    rng = random.Random(seed)
    starts = list(range(0, n - block + 1))
    vals = []
    for _ in range(reps):
        tot, cnt = 0.0, 0
        while cnt < n:
            s = rng.choice(starts)
            seg = diffs[s:s + block]
            tot += sum(seg); cnt += len(seg)
        vals.append(100 * (tot / cnt) / base_mae)
    vals.sort()
    return [round(vals[int(0.025 * reps)], 4), round(vals[int(0.975 * reps)], 4)]


def evaluate(rows, base_key="pred_M1", **kw):
    preds = [r[base_key] for r in rows]
    ys = [r["y_d1"] for r in rows]
    trad = [r["tradable"] for r in rows]
    adapt, thetas = adaptive_preds(preds, ys, **kw)
    sl = slice(BURN_IN, None)
    b, a, y, tr = preds[sl], adapt[sl], ys[sl], trad[sl]
    half = len(y) // 2
    def imp(bb, aa, yy):
        return 100 * (mae(bb, yy) - mae(aa, yy)) / mae(bb, yy)
    sn_b, n_strong = strong_net(b, tr, b)
    sn_a, _ = strong_net(a, tr, b)
    return {
        "n_scored": len(y), "burn_in": BURN_IN,
        "base_mae_pct": round(100 * mae(b, y), 4),
        "adapt_mae_pct": round(100 * mae(a, y), 4),
        "mae_improvement_pct": round(imp(b, a, y), 4),
        "mae_improvement_ci95": block_bootstrap_ci(b, a, y),
        "da_base": round(da(b, y), 4), "da_adapt": round(da(a, y), 4),
        "da_diff_pp": round(100 * (da(a, y) - da(b, y)), 3),
        "half1_improvement_pct": round(imp(b[:half], a[:half], y[:half]), 4),
        "half2_improvement_pct": round(imp(b[half:], a[half:], y[half:]), 4),
        "strong_net_base_pct": round(100 * sn_b, 4),
        "strong_net_adapt_pct": round(100 * sn_a, 4),
        "strong_n": n_strong,
        "theta_b_range": [round(min(t[1] for t in thetas[BURN_IN:]), 4),
                          round(max(t[1] for t in thetas[BURN_IN:]), 4)],
        "theta_a_range_pct": [round(100 * min(t[0] for t in thetas[BURN_IN:]), 4),
                              round(100 * max(t[0] for t in thetas[BURN_IN:]), 4)],
        "mean_abs_db": round(statistics.fmean(
            abs(thetas[i][1] - thetas[i - 1][1])
            for i in range(BURN_IN, len(thetas))), 5),
    }


def verdict(res):
    gates = {
        "mae>=+0.30%": res["mae_improvement_pct"] >= 0.30,
        "ci_lower>0": res["mae_improvement_ci95"][0] > 0,
        "da_diff>=-0.5pp": res["da_diff_pp"] >= -0.5,
        "halves>=0": res["half1_improvement_pct"] >= 0 and res["half2_improvement_pct"] >= 0,
        "strong_net_not_worse": res["strong_net_adapt_pct"] >= res["strong_net_base_pct"],
    }
    return {"status": "GO" if all(gates.values()) else "NO-GO", "gates": gates}


def load_rows(path=HERE / "daily-logic-p0-preds.csv.gz"):
    with gzip.open(path, "rt") as fh:
        return [{k: (v if k == "date" else float(v)) for k, v in r.items()}
                for r in csv.DictReader(fh)]


def main():
    rows = load_rows()
    primary = evaluate(rows)
    out = {
        "registration": "adaptive-calibration-registration-2026-12-19.md",
        "base": "pred_M1 (shadow E logic), frozen",
        "primary_affine_ew_ridge_hl60": primary,
        "verdict": verdict(primary),
        "diagnostics_not_selectable": {
            "half_life_30": evaluate(rows, half_life=30.0),
            "half_life_120": evaluate(rows, half_life=120.0),
            "base_B0_affine_hl60": evaluate(rows, base_key="pred_B0"),
            "bias_only_hl60": evaluate(rows, bias_only=True),
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    (HERE / "adaptive-calibration-2026-12-19.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
