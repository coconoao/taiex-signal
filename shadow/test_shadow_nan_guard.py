#!/usr/bin/env python3
"""origin 列 NaN guard 自測（2026-12-15 shadow 首跑 Input X NaN 回歸）。

情境：chips/futures cache 缺 D-1 盤後列時 build_panel 無 ffill，
origin 列籌碼特徵 NaN；guard 須在 Ridge 前攔下並回報缺欄/來源日期，
完整資料則放行。用法：python shadow/test_shadow_nan_guard.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "e1_run"))
sys.path.insert(0, str(Path(__file__).parent))
from e1_premarket_ablation import build_panel, full_features  # noqa
import shadow_daily as sd  # noqa

rng = np.random.default_rng(7)
cal = pd.bdate_range("2026-06-01", periods=160)  # 最後一列 = origin
origin, prev = cal[-1], cal[-2]

def frames(chips_last):
    mkt = pd.DataFrame({c: 100 + np.cumsum(rng.normal(0, 1, len(cal)))
                        for c in ["TAIEX", "SOX", "TSM", "VIX", "US10Y",
                                  "USDTWD", "KOSPI", "N225"]}, index=cal)
    idx = cal[cal <= chips_last]
    chips = pd.DataFrame({"foreign_net": rng.normal(0, 10, len(idx)),
                          "trust_net": rng.normal(0, 5, len(idx))}, index=idx)
    margin = pd.DataFrame({"margin_bal": 1000 + np.cumsum(rng.normal(0, 1, len(idx))),
                           "margin_units": 500.0, "short_units": 50.0}, index=idx)
    futures = pd.DataFrame({"foreign_oi_net": rng.normal(0, 100, len(idx))}, index=idx)
    return mkt, chips, margin, futures

def report(chips_last):
    mkt, chips, margin, futures = frames(chips_last)
    Xf = full_features(build_panel(mkt, chips, margin, futures))
    return sd.origin_nan_report(Xf, {"chips": chips, "futures": futures}), Xf

# 完整：chips 到 D-1 -> origin 列無 NaN，放行
rep, Xf = report(prev)
assert rep is None, rep
assert np.isfinite(Xf.iloc[-1]).all()

# 缺 D-1（chips 只到 D-2，如 2026-12-15 首跑）-> 攔下並指出籌碼/期貨欄
rep, Xf = report(cal[-3])
assert rep is not None
assert any(c.startswith("chips:") for c in rep["nan_features"]), rep
assert any(c.startswith("futures:") for c in rep["nan_features"]), rep
assert rep["source_last_dates"]["chips"] == cal[-3].strftime("%Y-%m-%d"), rep
# 舊行為會在此崩潰：Ridge predict 吃 NaN 列
try:
    sd.ridge_pred(Xf.values[:-10], rng.normal(0, 0.01, len(Xf) - 10),
                  Xf.values[[-1]], np.ones(Xf.shape[1]))
    raise AssertionError("expected NaN crash without guard")
except ValueError as e:
    assert "NaN" in str(e), e

print("test_shadow_nan_guard: PASS")
