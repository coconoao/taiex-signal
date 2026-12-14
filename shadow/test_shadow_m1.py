#!/usr/bin/env python3
"""E 組 M1 殘差 shadow 自測（合成資料 + 本機 cache 整合，不寫正式記錄）。

用法：venv/bin/python shadow/test_shadow_m1.py
涵蓋：beta 過原點 OLS/clip/fallback、has=0 列排除與 beta 項歸零、
特徵 22+has 與籌碼 x16 懲罰、scaler 只 fit 訓練窗的等價手算、
起始日閘門（12/14 不計、12/15 起算）、登記檔與程式常數一致、
整合：同 cache 跑 origin 2026-12-14（E 欄位 null）與 monkeypatch
起始日後的啟用路徑（E 預測/beta 有限、strong 為 bool）。
"""
from __future__ import annotations
import json, sys, tempfile
from datetime import date
from pathlib import Path

import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "e1_run"))
sys.path.insert(0, str(Path(__file__).parent))
import shadow_daily as sd  # noqa: E402

rng = np.random.default_rng(42)

def test_beta():
    night = rng.normal(0, 0.01, 400)
    y = 0.9 * night + rng.normal(0, 0.001, 400)
    beta = sd.estimate_beta(y, night, np.ones(400))
    assert abs(beta - 0.9) < 0.05, beta
    # clip 上下界
    assert sd.estimate_beta(3.0 * night, night, np.ones(400)) == 1.5
    assert sd.estimate_beta(-2.0 * night, night, np.ones(400)) == 0.0
    # has=0 列毒化不影響 beta（只用 has=1 列）
    night2 = np.concatenate([night, [0.5, -0.5] * 50])
    y2 = np.concatenate([y, [1.0, 1.0] * 50])
    has2 = np.concatenate([np.ones(400), np.zeros(100)])
    assert sd.estimate_beta(y2, night2, has2) == beta
    # fallback：可用列 <=50 / 全 has=0 -> 1.0
    assert sd.estimate_beta(y[:50], night[:50], np.ones(50)) == 1.0
    assert sd.estimate_beta(y, night, np.zeros(400)) == 1.0
    print("beta OK", round(beta, 4))

def test_features():
    cols22 = (["ret1:SOX", "ret1:TSM", "ret1:VIX", "ret1:US10Y", "ret1:N225",
               "ret1:KOSPI", "ret1:USDTWD", "local:ret1", "local:mom5",
               "local:dev20", "local:vol10", "chips:foreign_net_norm60",
               "chips:foreign_net_streak", "chips:trust_net_norm60",
               "chips:trust_net_streak", "margin:bal_chg5", "margin:bal_dev60",
               "margin:divergence5", "margin:short_chg5", "margin:ratio_dev60",
               "futures:oi_z120", "futures:oi_diff5_sd"])
    assert len(cols22) == 22
    Xf = pd.DataFrame(rng.normal(size=(10, 22)), columns=cols22)
    Xd = Xf.assign(tx_night_ret=0.01, tx_night_open_gap=0.0,
                   tx_night_intra_ret=0.01, has_night_session=1.0)
    Xe, pen = sd.build_e_features(Xf, Xd)
    assert list(Xe.columns) == cols22 + ["has_night_session"]
    for c in ("tx_night_ret", "tx_night_open_gap", "tx_night_intra_ret"):
        assert c not in Xe.columns
    chip = [c.startswith(sd.CHIP_PREFIX) for c in Xe.columns]
    assert (pen[chip] == 16.0).all() and (pen[~np.array(chip)] == 1.0).all()
    assert pen[-1] == 1.0  # has_night_session 不收縮
    print("features OK 23 cols, chip x16:", int(sum(chip)))

def test_m1_pred():
    n, p = 600, 23
    X = rng.normal(size=(n, p)); Xte = rng.normal(size=(1, p))
    pen = np.where(np.arange(p) >= 11, 16.0, 1.0); pen[-1] = 1.0
    night = rng.normal(0, 0.01, n); has = (rng.random(n) > 0.1).astype(float)
    y = 0.9 * night * has + 0.002 * X[:, 0] + rng.normal(0, 0.003, n)
    pred, beta = sd.m1_pred(X, y, Xte, pen, night, has, 0.02, 1.0)
    assert 0.0 <= beta <= 1.5 and np.isfinite(pred)
    # 手算等價：scaler 只 fit 訓練窗、alpha25、sqrt(penalty)、殘差目標
    resid = y - beta * night * has
    sc = StandardScaler().fit(X)
    manual = beta * 0.02 + Ridge(alpha=25.0).fit(
        sc.transform(X) / np.sqrt(pen), resid).predict(
        sc.transform(Xte) / np.sqrt(pen))[0]
    assert abs(pred - manual) < 1e-12, (pred, manual)
    # has_te=0：beta 項歸零，與 night_ret_te 取值無關
    p0a, _ = sd.m1_pred(X, y, Xte, pen, night, has, 0.02, 0.0)
    p0b, _ = sd.m1_pred(X, y, Xte, pen, night, has, 9.99, 0.0)
    assert p0a == p0b
    # has_te=1：差 = beta * night 差
    p1, _ = sd.m1_pred(X, y, Xte, pen, night, has, 0.03, 1.0)
    assert abs((p1 - pred) - beta * 0.01) < 1e-12
    print("m1_pred OK pred", round(pred, 6), "beta", round(beta, 4))

def test_gate_and_registration():
    assert not sd.e_active_for(date(2026, 12, 14))
    assert sd.e_active_for(date(2026, 12, 15))
    reg = json.loads((Path(__file__).parent / "m1-registration.json")
                     .read_text(encoding="utf-8"))
    assert reg["start_origin"] == sd.E_START_ORIGIN.isoformat() == "2026-12-15"
    assert reg["model_version_e"] == sd.MODEL_VERSION_E
    feats = reg["frozen_spec"]["features"]
    assert len(feats) == 23 and feats[-1] == "has_night_session"
    assert not {"tx_night_ret", "tx_night_open_gap",
                "tx_night_intra_ret"} & set(feats)
    print("gate+registration OK")

def run_daily(record: Path):
    argv = sys.argv
    sys.argv = ["shadow_daily.py", "--cache-dir", str(ROOT / "e1_run" / "data"),
                "--origin", "2026-12-14", "--record", str(record)]
    try:
        sd.main()
    finally:
        sys.argv = argv
    return json.loads(record.read_text(encoding="utf-8").splitlines()[-1])

def test_integration():
    cache = ROOT / "e1_run" / "data"
    if not (cache / "market_history.csv").exists():
        print("integration SKIP: no local cache"); return
    with tempfile.TemporaryDirectory() as tmp:
        # 起始日前（真實起始日 12/15）：E 欄位 null、不計數，A-D 照常產出
        row = run_daily(Path(tmp) / "pre.jsonl")
        assert row["forecast_origin"] == "2026-12-14"
        assert row["pred_e_m1_d1"] is None and row["beta_e_m1_d1"] is None
        assert row["strong_e_m1_d1"] is None
        assert row["e_counts_as_origin"] is False
        assert row["e_record_status"] == "pre_start_excluded"
        for g in "abcd":
            assert np.isfinite(row[f"pred_{g}_d1"]), g
        # 啟用路徑：monkeypatch 起始日到 12/14（不改檔案、不寫正式記錄）
        orig = sd.E_START_ORIGIN
        sd.E_START_ORIGIN = date(2026, 12, 14)
        try:
            row2 = run_daily(Path(tmp) / "active.jsonl")
        finally:
            sd.E_START_ORIGIN = orig
        assert row2["e_counts_as_origin"] is True
        for h in (1, 2, 3):
            assert np.isfinite(row2[f"pred_e_m1_d{h}"])
            assert 0.0 <= row2[f"beta_e_m1_d{h}"] <= 1.5
        assert isinstance(row2["strong_e_m1_d1"], bool)
        assert row2["strong_e_m1_d1"] == (abs(row2["pred_e_m1_d1"]) >= 0.005)
        # A-D 不受 E 啟用影響
        for g in "abcd":
            for h in (1, 2, 3):
                assert row[f"pred_{g}_d{h}"] == row2[f"pred_{g}_d{h}"], (g, h)
        print("integration OK E d1", round(row2["pred_e_m1_d1"], 6),
              "beta d1/d2/d3", [round(row2[f"beta_e_m1_d{h}"], 4) for h in (1, 2, 3)],
              "strong", row2["strong_e_m1_d1"])

if __name__ == "__main__":
    test_beta(); test_features(); test_m1_pred()
    test_gate_and_registration(); test_integration()
    print("ALL M1 SELF-TESTS PASSED")
