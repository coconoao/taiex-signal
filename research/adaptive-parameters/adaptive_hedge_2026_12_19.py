#!/usr/bin/env python3
"""自適應 v3：Hedge 專家聚合（Claude 子代理寫，Muse 驗證，2026-12-19）。
登記 adaptive-hedge-registration-2026-12-19.md，判準驗證前凍結。"""
from __future__ import annotations
import json, math, statistics
from adaptive_calibration_2026_12_19 import (BURN_IN, block_bootstrap_ci,
    da, load_rows, mae, strong_net, verdict)

GAINS = (0.5, 0.7, 0.85, 1.0, 1.15)
ETA, SCALE = 1.0, 0.01

def hedge_preds(preds, ys, eta=ETA):
    cum_loss = [0.0] * len(GAINS)
    out, weights = [], []
    for t, p in enumerate(preds):
        m = min(cum_loss)
        w = [math.exp(-eta * (l - m) / SCALE) for l in cum_loss]
        tot = sum(w); w = [v / tot for v in w]
        weights.append(w)
        out.append(sum(wi * g for wi, g in zip(w, GAINS)) * p)
        for i, g in enumerate(GAINS):
            cum_loss[i] += abs(g * p - ys[t])
    return out, weights

def evaluate(rows, eta=ETA):
    preds=[r["pred_M1"] for r in rows]; ys=[r["y_d1"] for r in rows]
    trad=[r["tradable"] for r in rows]
    adapt, weights = hedge_preds(preds, ys, eta)
    sl=slice(BURN_IN,None); b,a,y,tr=preds[sl],adapt[sl],ys[sl],trad[sl]
    half=len(y)//2
    imp=lambda bb,aa,yv: 100*(mae(bb,yv)-mae(aa,yv))/mae(bb,yv)
    sn_b,n=strong_net(b,tr,b); sn_a,_=strong_net(a,tr,b)
    return {"n_scored":len(y),"base_mae_pct":round(100*mae(b,y),4),
      "hedge_mae_pct":round(100*mae(a,y),4),
      "mae_improvement_pct":round(imp(b,a,y),4),
      "mae_improvement_ci95":block_bootstrap_ci(b,a,y),
      "da_base":round(da(b,y),4),"da_adapt":round(da(a,y),4),
      "da_diff_pp":round(100*(da(a,y)-da(b,y)),3),
      "half1_improvement_pct":round(imp(b[:half],a[:half],y[:half]),4),
      "half2_improvement_pct":round(imp(b[half:],a[half:],y[half:]),4),
      "strong_net_base_pct":round(100*sn_b,4),
      "strong_net_adapt_pct":round(100*sn_a,4),"strong_n":n,
      "final_weights":{str(g):round(weights[-1][i],4) for i,g in enumerate(GAINS)},
      "mean_effective_gain":round(statistics.fmean(
          sum(wi*g for wi,g in zip(w,GAINS)) for w in weights[BURN_IN:]),4)}

def main():
    rows=load_rows(); primary=evaluate(rows)
    out={"registration":"adaptive-hedge-registration-2026-12-19.md",
      "primary_hedge_eta1":primary,"verdict":verdict(primary),
      "diagnostics_not_selectable":{"eta_0.5":evaluate(rows,0.5),
                                     "eta_2.0":evaluate(rows,2.0)}}
    print(json.dumps(out,ensure_ascii=False,indent=2))
    from pathlib import Path
    Path(__file__).with_name("adaptive-hedge-2026-12-19.json").write_text(
        json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":
    main()
