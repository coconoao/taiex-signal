#!/usr/bin/env python3
"""自適應參數 v2：RLS 線上係數更新驗證（Claude 子代理寫，Muse 驗證）。

登記：adaptive-rls-registration-2026-12-19.md（判準驗證前凍結）。
θ_t 每日 RLS 更新（遺忘半衰期 250、α=10、標準化統計暖機窗凍結），
對照 expanding ridge 每 20 日重訓。只用標準函式庫（手寫矩陣運算，
21 維）。無網路、不切正式模型。
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from adaptive_calibration_2026_12_19 import block_bootstrap_ci, da, mae

HERE = Path(__file__).resolve().parent
BURN_IN = 500
ALPHA = 10.0
HALF_LIFE = 250.0


def load_panel(path=HERE / "dev_panel_plateau.csv"):
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    feats = [c for c in rows[0] if c not in ("date", "y_d1", "y_d2", "y_d3")]
    X, y, dates = [], [], []
    for r in rows:
        try:
            X.append([float(r[c]) if r[c] != "" else 0.0 for c in feats])
            y.append(float(r["y_d1"])); dates.append(r["date"])
        except ValueError:
            continue
    return feats, X, y, dates


def standardize(X, burn_in=BURN_IN):
    d = len(X[0])
    mu = [statistics.fmean(X[t][j] for t in range(burn_in)) for j in range(d)]
    sd = [statistics.pstdev([X[t][j] for t in range(burn_in)]) or 1.0
          for j in range(d)]
    return [[(v - mu[j]) / sd[j] for j, v in enumerate(row)] for row in X]


def rls_preds(X, y, half_life=HALF_LIFE, alpha=ALPHA, burn_in=BURN_IN):
    """θ_t 只用 s<t；暖機期也更新（計分自 burn_in 起）。"""
    lam = 0.5 ** (1.0 / half_life)
    d = len(X[0])
    theta = [0.0] * d
    P = [[(1.0 / alpha) if i == j else 0.0 for j in range(d)] for i in range(d)]
    out, norms, dthetas = [], [], []
    for t, x in enumerate(X):
        out.append(sum(th * v for th, v in zip(theta, x)))
        norms.append(sum(th * th for th in theta) ** 0.5)
        # RLS update with (x_t, y_t) -> θ_{t+1}
        Px = [sum(P[i][j] * x[j] for j in range(d)) for i in range(d)]
        denom = lam + sum(x[i] * Px[i] for i in range(d))
        gain = [v / denom for v in Px]
        err = y[t] - out[-1]
        dthetas.append(sum(abs(g * err) for g in gain))
        theta = [th + g * err for th, g in zip(theta, gain)]
        P = [[(P[i][j] - gain[i] * Px[j]) / lam for j in range(d)]
             for i in range(d)]
    return out, norms, dthetas


def ridge_solve(X, y, alpha=ALPHA):
    d = len(X[0])
    A = [[alpha if i == j else 0.0 for j in range(d)] for i in range(d)]
    b = [0.0] * d
    for x, yy in zip(X, y):
        for i in range(d):
            b[i] += x[i] * yy
            for j in range(d):
                A[i][j] += x[i] * x[j]
    # Gaussian elimination
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(d):
        piv = max(range(c, d), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        for r in range(d):
            if r != c and M[c][c]:
                f = M[r][c] / M[c][c]
                M[r] = [v - f * w for v, w in zip(M[r], M[c])]
    return [M[i][d] / M[i][i] for i in range(d)]


def periodic_refit_preds(X, y, refit_every=20, alpha=ALPHA, burn_in=BURN_IN):
    out = [0.0] * len(X)
    theta = ridge_solve(X[:burn_in], y[:burn_in], alpha)
    for t in range(len(X)):
        if t >= burn_in and (t - burn_in) % refit_every == 0 and t > burn_in:
            theta = ridge_solve(X[:t], y[:t], alpha)
        out[t] = sum(th * v for th, v in zip(theta, X[t]))
    return out


def evaluate(X, y, half_life=HALF_LIFE):
    Xs = standardize(X)
    adapt, norms, dth = rls_preds(Xs, y, half_life=half_life)
    base = periodic_refit_preds(Xs, y)
    sl = slice(BURN_IN, None)
    b, a, yy = base[sl], adapt[sl], y[sl]
    half = len(yy) // 2
    imp = lambda bb, aa, yv: 100 * (mae(bb, yv) - mae(aa, yv)) / mae(bb, yv)
    return {
        "n_scored": len(yy),
        "base_periodic_mae_pct": round(100 * mae(b, yy), 4),
        "rls_mae_pct": round(100 * mae(a, yy), 4),
        "zero_mae_pct": round(100 * mae([0.0] * len(yy), yy), 4),
        "mae_improvement_pct": round(imp(b, a, yy), 4),
        "mae_improvement_ci95": block_bootstrap_ci(b, a, yy),
        "da_base": round(da(b, yy), 4), "da_rls": round(da(a, yy), 4),
        "da_diff_pp": round(100 * (da(a, yy) - da(b, yy)), 3),
        "half1_improvement_pct": round(imp(b[:half], a[:half], yy[:half]), 4),
        "half2_improvement_pct": round(imp(b[half:], a[half:], yy[half:]), 4),
        "theta_norm_range": [round(min(norms[BURN_IN:]), 5),
                             round(max(norms[BURN_IN:]), 5)],
        "mean_abs_dtheta": round(statistics.fmean(dth[BURN_IN:]), 6),
    }


def verdict(res):
    gates = {
        "mae>=+0.30%": res["mae_improvement_pct"] >= 0.30,
        "ci_lower>0": res["mae_improvement_ci95"][0] > 0,
        "da_diff>=-0.5pp": res["da_diff_pp"] >= -0.5,
        "halves>=0": res["half1_improvement_pct"] >= 0 and res["half2_improvement_pct"] >= 0,
    }
    return {"status": "GO" if all(gates.values()) else "NO-GO", "gates": gates}


def main():
    feats, X, y, dates = load_panel()
    primary = evaluate(X, y)
    out = {
        "registration": "adaptive-rls-registration-2026-12-19.md",
        "features": feats, "panel": f"{dates[0]}..{dates[-1]} n={len(y)}",
        "primary_rls_hl250": primary, "verdict": verdict(primary),
        "diagnostics_not_selectable": {
            "half_life_125": evaluate(X, y, half_life=125.0),
            "half_life_500": evaluate(X, y, half_life=500.0),
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    (HERE / "adaptive-rls-2026-12-19.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
