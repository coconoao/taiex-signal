#!/usr/bin/env python3
"""E1: premarket-origin paired ablation, price+intl+region vs full features.

Adapted from Gemini draft with corrections:
- Feature definitions mirror repo pipeline.build() exactly (11 vs 22 features),
  not Gemini's expanded lag/raw set.
- Primary判定: fixed production alpha=25 both sets (GPT critique).
  Nested RidgeCV alpha only as dev sensitivity.
- Flat (zero-return) baseline included, three-way paired.
- Joint block bootstrap across horizons (same resampled origins), primary
  statistic = equal-weight mean MAE improvement; block 5/10/20 sensitivity.
- Holdout = most recent 250 common origins with all 3 horizons mature; sealed.
- Scaler inside pipeline so inner CV refits it per fold.
Read-only w.r.t. production; local CSVs only.
"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
DATA = HERE / "data"
HORIZONS = [1, 2, 3]
HOLDOUT = 250
MIN_TRAIN, STEP, EMBARGO = 500, 20, 2
ALPHA_GRID = np.logspace(-2, 4, 25)
SEED = 42

def load(name):
    df = pd.read_csv(DATA / name, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()

def manifest():
    out = {}
    for name in ["market_history.csv", "chips.csv", "margin.csv", "futures.csv"]:
        p = DATA / name
        df = load(name)
        out[name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                     "bytes": p.stat().st_size, "rows": int(len(df)),
                     "min_date": str(df.index.min().date()), "max_date": str(df.index.max().date()),
                     "columns": list(df.columns),
                     "non_null": {c: int(df[c].notna().sum()) for c in df.columns}}
    (DATA / "manifest.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out

def asof_before(cal_index, series):
    """Latest observation with local date strictly before origin date D."""
    s = series.dropna().sort_index()
    left = pd.DataFrame({"date": cal_index})
    right = s.rename("v").reset_index().rename(columns={s.index.name or "index": "d"})
    m = pd.merge_asof(left, right, left_on="date", right_on="d",
                      direction="backward", allow_exact_matches=False)
    return pd.Series(m["v"].values, index=cal_index)

def build_panel(mkt, chips, margin, futures):
    cal = mkt["TAIEX"].dropna().index
    panel = pd.DataFrame(index=cal)
    panel.index.name = "date"
    panel["close_D"] = mkt["TAIEX"].reindex(cal)
    panel["base"] = panel["close_D"].shift(1)          # TAIEX D-1 close, known 08:30 D
    for c in ["SOX", "TSM", "VIX", "US10Y", "USDTWD", "KOSPI", "N225"]:
        panel[c] = asof_before(cal, mkt[c])            # latest close dated < D
    def post(df, prefix, ffill=None):
        r = df.reindex(cal)
        if ffill: r = r.ffill(limit=ffill)
        r = r.shift(1)                                  # D-1 post-close, known 08:30 D
        r.columns = [f"{prefix}_{c}" for c in r.columns]
        return r
    panel = pd.concat([panel, post(chips, "chips"), post(margin, "margin", ffill=3),
                       post(futures, "futures")], axis=1)
    for h in HORIZONS:
        fc = panel["close_D"].shift(-(h - 1))
        panel[f"target_close_h{h}"] = fc
        panel[f"target_ret_h{h}"] = fc / panel["base"] - 1.0
    panel["rv20"] = panel["base"].pct_change().rolling(20, min_periods=15).std()
    return panel

def price_features(p):
    """Repo build(): GLOBAL+REGION 1d returns + local 4 = 11."""
    X = pd.DataFrame(index=p.index)
    for c in ["SOX", "TSM", "VIX", "US10Y", "N225", "KOSPI", "USDTWD"]:
        X[f"ret1:{c}"] = p[c].pct_change()
    t = p["base"]
    X["local:ret1"] = t.pct_change()
    X["local:mom5"] = t.pct_change(5)
    X["local:dev20"] = t / t.rolling(20).mean() - 1
    X["local:vol10"] = t.pct_change().rolling(10).std()
    return X

def full_features(p):
    """Price set + repo chips(4)/margin(5)/futures(2) = 22."""
    X = price_features(p)
    for k in ["foreign_net", "trust_net"]:
        c = p[f"chips_{k}"]
        X[f"chips:{k}_norm60"] = c / c.abs().rolling(60, min_periods=20).mean()
        s = np.sign(c)
        X[f"chips:{k}_streak"] = s.groupby((s != s.shift()).cumsum()).cumsum().clip(-10, 10)
    b = p["margin_margin_bal"]
    X["margin:bal_chg5"] = b.pct_change(5)
    X["margin:bal_dev60"] = b / b.rolling(60, min_periods=20).mean() - 1
    X["margin:divergence5"] = b.pct_change(5) - p["base"].pct_change(5)
    sh = p["margin_short_units"]; ratio = sh / p["margin_margin_units"]
    X["margin:short_chg5"] = sh.pct_change(5)
    X["margin:ratio_dev60"] = ratio / ratio.rolling(60, min_periods=20).mean() - 1
    o = p["futures_foreign_oi_net"]
    sd = o.rolling(120, min_periods=40).std()
    X["futures:oi_z120"] = (o - o.rolling(120, min_periods=40).mean()) / sd
    X["futures:oi_diff5_sd"] = o.diff(5) / sd
    return X

class PurgedSplit:
    def __init__(self, n_splits=5, purge=3): self.n_splits, self.purge = n_splits, purge
    def split(self, X, y=None, groups=None):
        n = len(X); fold = n // (self.n_splits + 1)
        for i in range(1, self.n_splits + 1):
            vs, ve = i * fold, (i + 1) * fold if i < self.n_splits else n
            te = vs - self.purge
            if te >= 30:
                yield np.arange(te), np.arange(vs, ve)
    def get_n_splits(self, X=None, y=None, groups=None): return self.n_splits

def walk_forward(X, panel, h, mode):
    """mode: 'alpha25' primary or 'nested' sensitivity. Expanding, purged."""
    y = panel[f"target_ret_h{h}"]
    recs = []
    for bs in range(MIN_TRAIN, len(X), STEP):
        be = min(bs + STEP, len(X))
        cut = bs - (h + EMBARGO)               # train origins s <= bs-h-embargo-1 (conservative)
        if mode == "alpha25":
            model = make_pipeline(StandardScaler(), Ridge(alpha=25.0))
        else:
            model = make_pipeline(StandardScaler(),
                                  RidgeCV(alphas=ALPHA_GRID, scoring="neg_mean_absolute_error",
                                          cv=PurgedSplit(5, h + EMBARGO)))
        model.fit(X.iloc[:cut], y.iloc[:cut])
        pred = model.predict(X.iloc[bs:be])
        alpha = 25.0 if mode == "alpha25" else float(model[-1].alpha_)
        for off, idx in enumerate(range(bs, be)):
            base, act = float(panel["base"].iloc[idx]), float(panel[f"target_close_h{h}"].iloc[idx])
            pr = float(pred[off]); pc = base * (1 + pr)
            recs.append({"date": X.index[idx], "base": base, "actual": act,
                         "pred_close": pc, "actual_ret": float(y.iloc[idx]), "pred_ret": pr,
                         "abs_err": abs(pc - act), "rv20": float(panel["rv20"].iloc[idx]),
                         "alpha": alpha})
    return pd.DataFrame(recs).set_index("date")

def dm_test(err_base, err_new, h):
    d = err_base - err_new; n = len(d); dm_ = d.mean(); lag = max(h - 1, 1)
    dc = d - dm_; var = dc @ dc / n
    for L in range(1, lag + 1):
        var += 2 * (1 - L / (lag + 1)) * (dc[L:] @ dc[:-L]) / n
    if var <= 1e-16: return {"dm_stat": 0.0, "p_one_sided": 1.0}
    stat = dm_ / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"dm_stat": float(stat), "p_one_sided": float(1 - stats.t.cdf(stat, df=n - 1))}

def joint_bootstrap(err_p, err_f, block, n_boot=5000):
    """err_p/err_f: dict h->array on identical origins. Positive = full better.
    Joint resampling: same origin blocks for all horizons."""
    rng = np.random.default_rng(SEED)
    n = len(err_p[1]); n_blocks = int(np.ceil(n / block))
    starts = np.arange(n - block + 1)
    mae_p = {h: err_p[h].mean() for h in HORIZONS}
    avg_imp, per_h = [], {h: [] for h in HORIZONS}
    for _ in range(n_boot):
        idx = (rng.choice(starts, size=n_blocks)[:, None] + np.arange(block)).ravel()[:n]
        imps = []
        for h in HORIZONS:
            imp = (err_p[h][idx].mean() - err_f[h][idx].mean()) / mae_p[h] * 100
            per_h[h].append(imp); imps.append(imp)
        avg_imp.append(np.mean(imps))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"block": block, "avg_improve_pct_ci95": q(avg_imp),
            "avg_prob_positive": float(np.mean(np.array(avg_imp) > 0)),
            "per_horizon_improve_pct_ci95": {f"D+{h}": q(per_h[h]) for h in HORIZONS}}

def metrics(df_p, df_f, h):
    assert (df_p.index == df_f.index).all()
    flat_err = (df_p["actual"] - df_p["base"]).abs()
    mae = lambda s: float(s.mean())
    nz = df_p["actual_ret"] != 0
    da = lambda df: float((np.sign(df.loc[nz, "pred_ret"]) == np.sign(df.loc[nz, "actual_ret"])).mean() * 100)
    nmae = lambda df: float(((df["pred_ret"] - df["actual_ret"]).abs() / df["rv20"]).mean())
    return {"n_oos": int(len(df_p)), "oos_start": str(df_p.index.min().date()),
            "oos_end": str(df_p.index.max().date()),
            "mae_price": mae(df_p["abs_err"]), "mae_full": mae(df_f["abs_err"]),
            "mae_flat": mae(flat_err),
            "improve_full_vs_price_pct": (mae(df_p["abs_err"]) - mae(df_f["abs_err"])) / mae(df_p["abs_err"]) * 100,
            "improve_price_vs_flat_pct": (mae(flat_err) - mae(df_p["abs_err"])) / mae(flat_err) * 100,
            "improve_full_vs_flat_pct": (mae(flat_err) - mae(df_f["abs_err"])) / mae(flat_err) * 100,
            "da_price_pct": da(df_p), "da_full_pct": da(df_f), "da_diff_pct": da(df_f) - da(df_p),
            "nmae_price": nmae(df_p), "nmae_full": nmae(df_f),
            "median_alpha_price": float(df_p["alpha"].median()),
            "median_alpha_full": float(df_f["alpha"].median()),
            "dm_full_vs_price": dm_test(df_p["abs_err"].values, df_f["abs_err"].values, h)}

def run(Xp, Xf, panel, mode):
    out, errs_p, errs_f = {}, {}, {}
    for h in HORIZONS:
        dp, df = walk_forward(Xp, panel, h, mode), walk_forward(Xf, panel, h, mode)
        out[f"D+{h}"] = metrics(dp, df, h)
        errs_p[h], errs_f[h] = dp["abs_err"].values, df["abs_err"].values
        print(mode, f"D+{h}", "MAE price %.2f full %.2f flat %.2f imp %+.3f%% DA %.2f/%.2f" % (
            out[f"D+{h}"]["mae_price"], out[f"D+{h}"]["mae_full"], out[f"D+{h}"]["mae_flat"],
            out[f"D+{h}"]["improve_full_vs_price_pct"], out[f"D+{h}"]["da_price_pct"], out[f"D+{h}"]["da_full_pct"]))
    out["avg_improve_full_vs_price_pct"] = float(np.mean(
        [out[f"D+{h}"]["improve_full_vs_price_pct"] for h in HORIZONS]))
    out["joint_bootstrap"] = [joint_bootstrap(errs_p, errs_f, b) for b in (5, 10, 20)]
    return out

def main():
    man = manifest()
    panel = build_panel(load("market_history.csv"), load("chips.csv"),
                        load("margin.csv"), load("futures.csv"))
    Xp, Xf = price_features(panel), full_features(panel)
    targets = [f"target_ret_h{h}" for h in HORIZONS] + [f"target_close_h{h}" for h in HORIZONS]
    valid = Xp.notna().all(axis=1) & Xf.notna().all(axis=1) & panel[targets + ["base", "rv20"]].notna().all(axis=1)
    clean = panel[valid]; Xp_c, Xf_c = Xp[valid], Xf[valid]
    print("common valid origins", len(clean), clean.index.min().date(), clean.index.max().date())
    dev_p, dev_f, dev_panel = Xp_c.iloc[:-HOLDOUT], Xf_c.iloc[:-HOLDOUT], clean.iloc[:-HOLDOUT]
    print("dev", len(dev_panel), dev_panel.index.min().date(), dev_panel.index.max().date(),
          "| sealed holdout", HOLDOUT, clean.index[-HOLDOUT].date(), clean.index[-1].date())
    report = {"experiment": "E1_premarket_paired_ablation",
              "primary": "fixed alpha=25 (production recipe); nested alpha = sensitivity only",
              "manifest": man,
              "common_origins": {"n": int(len(clean)), "start": str(clean.index.min().date()),
                                 "end": str(clean.index.max().date())},
              "dev": {"n": int(len(dev_panel)), "start": str(dev_panel.index.min().date()),
                      "end": str(dev_panel.index.max().date())},
              "sealed_holdout": {"n": HOLDOUT, "start": str(clean.index[-HOLDOUT].date()),
                                 "end": str(clean.index[-1].date()), "touched": False},
              "feature_counts": {"price_intl_region": int(Xp.shape[1]), "full": int(Xf.shape[1])},
              "price_features": list(Xp.columns), "full_features": list(Xf.columns),
              "alpha25_primary": run(dev_p, dev_f, dev_panel, "alpha25"),
              "nested_alpha_sensitivity": run(dev_p, dev_f, dev_panel, "nested")}
    # Supplementary: price-only on longer history (not paired; own sealed 250)
    valid_p = Xp.notna().all(axis=1) & panel[targets + ["base", "rv20"]].notna().all(axis=1)
    cp, Xpp = panel[valid_p], Xp[valid_p]
    supp = {}
    for h in HORIZONS:
        d = walk_forward(Xpp.iloc[:-HOLDOUT], cp.iloc[:-HOLDOUT], h, "alpha25")
        flat = (d["actual"] - d["base"]).abs().mean()
        nz = d["actual_ret"] != 0
        supp[f"D+{h}"] = {"n_oos": int(len(d)), "oos_start": str(d.index.min().date()),
                          "oos_end": str(d.index.max().date()), "mae_price": float(d["abs_err"].mean()),
                          "mae_flat": float(flat),
                          "da_price_pct": float((np.sign(d.loc[nz, "pred_ret"]) == np.sign(d.loc[nz, "actual_ret"])).mean() * 100)}
        print("price-extended", f"D+{h}", supp[f"D+{h}"])
    report["price_only_extended_history_alpha25"] = {
        "origins": {"n": int(len(cp)), "start": str(cp.index.min().date()), "end": str(cp.index.max().date())},
        "results": supp}
    out = HERE / "reports" / "e1_results.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("saved", out)

if __name__ == "__main__":
    main()
