#!/usr/bin/env python3
"""E1 holdout one-shot evaluation — PREPARED, NOT YET AUTHORIZED TO RUN.

Do NOT run against production data until 藍 explicitly authorizes opening
the sealed holdout. Running this consumes the holdout exactly once.

Frozen design (e1-audit.md section 6, price-layer-pr.md):
- Holdout pinned to the 250 mature common origins 2025-11-27..2026-12-09.
  Origins after 2026-12-09 are dropped before slicing, so a later run date
  (new trading days in Supabase) cannot silently shift the window.
- Recipe frozen: direct Ridge alpha=25, price 11 cols vs full 22 cols,
  same expanding walk-forward mechanics as the dev re-run
  (research_e1_formal_validation.walk_forward: step 20, purge h+2).
  Coefficients retrain on matured past origins only, as in production.
- Improvement convention: price vs full, denominator = full-feature MAE
  (the current production model is the baseline being improved on):
      improve_h = (mae_full_h - mae_price_h) / mae_full_h * 100
  Note the dev report quoted the mirror quantity (full vs price,
  denominator mae_price); signs are opposite, magnitudes differ slightly.
- Go requires ALL of: avg improve >= +0.5%; every horizon improve >= -0.3%;
  joint block bootstrap (block=10, n=5000, seed=42) avg-improve CI lower
  bound > -0.5%; direction accuracy drop <= 1.0pp per horizon;
  price MAE beats flat baseline at every horizon.

Guard: refuses to run unless E1_HOLDOUT_AUTHORIZED=1 is set in the
environment, so an accidental invocation cannot consume the holdout.
Reads the four production CSVs from E1_DATA_DIR (workflow GET-only fetch);
never writes to Supabase.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
sys.path.insert(0, str(_here.parent / "candidate-repo"))
import research_e1_formal_validation as base  # noqa: E402

HOLDOUT_N = 250
HOLDOUT_START = pd.Timestamp("2025-11-27")
HOLDOUT_END = pd.Timestamp("2026-12-09")
BLOCK, N_BOOT, SEED = 10, 5000, 42
OUT = Path(os.environ.get("E1_HOLDOUT_REPORT_PATH", "e1-holdout-oneshot.json"))


def price_improvement_pct(mae_price, mae_full):
    return (mae_full - mae_price) / mae_full * 100.0


def joint_bootstrap_price(err_p, err_f, block=BLOCK, n_boot=N_BOOT, seed=SEED):
    """Joint resampling of origins; positive = price layer better."""
    rng = np.random.default_rng(seed)
    n = len(err_p[1])
    n_blocks = int(np.ceil(n / block))
    starts = np.arange(n - block + 1)
    mae_f = {h: err_f[h].mean() for h in base.HORIZONS}
    avg_imp, per_h = [], {h: [] for h in base.HORIZONS}
    for _ in range(n_boot):
        idx = (rng.choice(starts, size=n_blocks)[:, None]
               + np.arange(block)).ravel()[:n]
        imps = []
        for h in base.HORIZONS:
            imp = (err_f[h][idx].mean() - err_p[h][idx].mean()) / mae_f[h] * 100
            per_h[h].append(imp)
            imps.append(imp)
        avg_imp.append(np.mean(imps))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"block": block, "n_boot": n_boot, "seed": seed,
            "avg_improve_pct_ci95": q(avg_imp),
            "avg_prob_positive": float(np.mean(np.array(avg_imp) > 0)),
            "per_horizon_improve_pct_ci95": {f"D+{h}": q(per_h[h])
                                             for h in base.HORIZONS}}


def go_decision(per_horizon, boot):
    """per_horizon: {'D+1': {improve_pct, da_price_pct, da_full_pct,
    mae_price, mae_flat}, ...}. Returns (go: bool, checks: dict)."""
    imps = [per_horizon[f"D+{h}"]["improve_pct"] for h in base.HORIZONS]
    checks = {
        "avg_improve_ge_0.5pct": bool(np.mean(imps) >= 0.5),
        "no_horizon_worse_than_0.3pct": bool(min(imps) >= -0.3),
        "bootstrap_ci_lower_gt_-0.5pct":
            bool(boot["avg_improve_pct_ci95"][0] > -0.5),
        "da_drop_le_1.0pp_each_horizon": bool(all(
            per_horizon[f"D+{h}"]["da_price_pct"]
            - per_horizon[f"D+{h}"]["da_full_pct"] >= -1.0
            for h in base.HORIZONS)),
        "price_beats_flat_each_horizon": bool(all(
            per_horizon[f"D+{h}"]["mae_price"]
            < per_horizon[f"D+{h}"]["mae_flat"] for h in base.HORIZONS)),
    }
    return all(checks.values()), checks


def main():
    if os.environ.get("E1_HOLDOUT_AUTHORIZED") != "1":
        raise SystemExit(
            "Refusing to run: holdout one-shot needs 藍's explicit "
            "authorization (set E1_HOLDOUT_AUTHORIZED=1 only after that).")
    man = base.manifest()
    panel = base.build_panel(base.load("market_history.csv"),
                             base.load("chips.csv"),
                             base.load("margin.csv"),
                             base.load("futures.csv"))
    Xp, Xf = base.price_features(panel), base.full_features(panel)
    targets = ([f"target_ret_h{h}" for h in base.HORIZONS]
               + [f"target_close_h{h}" for h in base.HORIZONS])
    valid = (Xp.notna().all(axis=1) & Xf.notna().all(axis=1)
             & panel[targets + ["base", "rv20"]].notna().all(axis=1))
    # Pin the window: drop origins after the pre-registered holdout end so
    # newer data cannot shift which 250 origins get evaluated.
    valid &= panel.index <= HOLDOUT_END
    clean = panel[valid]
    Xp_c, Xf_c = Xp[valid], Xf[valid]
    hold_idx = clean.index[-HOLDOUT_N:]
    assert len(hold_idx) == HOLDOUT_N, len(hold_idx)
    assert hold_idx[0] == HOLDOUT_START and hold_idx[-1] == HOLDOUT_END, (
        f"holdout window shifted: {hold_idx[0].date()}..{hold_idx[-1].date()} "
        f"(expected {HOLDOUT_START.date()}..{HOLDOUT_END.date()}); "
        "stop and investigate before consuming the holdout")

    per_h, errs_p, errs_f = {}, {}, {}
    for h in base.HORIZONS:
        dp = base.walk_forward(Xp_c, clean, h, "alpha25").loc[hold_idx]
        df = base.walk_forward(Xf_c, clean, h, "alpha25").loc[hold_idx]
        assert len(dp) == len(df) == HOLDOUT_N
        assert (dp.index == df.index).all()
        m = base.metrics(dp, df, h)
        m["improve_price_vs_full_pct"] = price_improvement_pct(
            m["mae_price"], m["mae_full"])
        per_h[f"D+{h}"] = m
        errs_p[h], errs_f[h] = dp["abs_err"].values, df["abs_err"].values
        print(f"D+{h} MAE price {m['mae_price']:.2f} full {m['mae_full']:.2f} "
              f"flat {m['mae_flat']:.2f} "
              f"improve {m['improve_price_vs_full_pct']:+.3f}% "
              f"DA {m['da_price_pct']:.2f}/{m['da_full_pct']:.2f}")

    boot = joint_bootstrap_price(errs_p, errs_f)
    go, checks = go_decision(
        {k: {"improve_pct": v["improve_price_vs_full_pct"],
             "da_price_pct": v["da_price_pct"],
             "da_full_pct": v["da_full_pct"],
             "mae_price": v["mae_price"], "mae_flat": v["mae_flat"]}
         for k, v in per_h.items()}, boot)
    report = {
        "experiment": "E1_holdout_oneshot",
        "holdout": {"n": HOLDOUT_N, "start": str(HOLDOUT_START.date()),
                    "end": str(HOLDOUT_END.date()), "consumed": True},
        "convention": "improve = (mae_full - mae_price) / mae_full * 100",
        "manifest": man,
        "per_horizon": per_h,
        "avg_improve_price_vs_full_pct": float(np.mean(
            [per_h[f"D+{h}"]["improve_price_vs_full_pct"]
             for h in base.HORIZONS])),
        "joint_bootstrap": boot,
        "go_checks": checks,
        "decision": "GO" if go else "NO-GO",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("decision", report["decision"], checks)
    print("saved", OUT)


if __name__ == "__main__":
    main()
