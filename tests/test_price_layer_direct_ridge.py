"""E1 candidate: direct-horizon Ridge uses the 11-feature price layer only."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from pipeline import (
    DIRECT_RIDGE_FEATURES,
    DIRECT_RIDGE_MODEL_VERSION,
    TICKERS,
    build,
    three_day_point_forecast,
)


def _market(periods=400):
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2024-01-01", periods=periods)
    data = {}
    for i, name in enumerate(TICKERS):
        data[name] = (100 + i * 10) * np.exp(
            np.cumsum(rng.normal(0.0002, 0.01, periods))
        )
    return pd.DataFrame(data, index=index)


def _layers(index):
    rng = np.random.default_rng(11)
    chips = pd.DataFrame(
        {"foreign_net": rng.normal(0, 1e9, len(index)),
         "trust_net": rng.normal(0, 1e8, len(index))}, index=index)
    margin = pd.DataFrame(
        {"margin_bal": 2e11 + np.cumsum(rng.normal(0, 1e8, len(index))),
         "margin_units": 1e6 + np.cumsum(rng.normal(0, 1e3, len(index))),
         "short_units": 1e5 + np.cumsum(rng.normal(0, 1e2, len(index)))},
        index=index)
    futures = pd.DataFrame(
        {"foreign_oi_net": np.cumsum(rng.normal(0, 100, len(index)))},
        index=index)
    return chips, margin, futures


class PriceLayerDirectRidgeTests(unittest.TestCase):
    def test_price_layer_has_exactly_11_features_without_chip_layers(self):
        market = _market()
        X, _, _ = build(market, None, None, h=1, futures=None)
        self.assertEqual(list(X.columns), list(DIRECT_RIDGE_FEATURES))
        self.assertEqual(len(X.columns), 11)
        for prefix in ("籌碼:", "信用:", "期貨:"):
            self.assertFalse(any(c.startswith(prefix) for c in X.columns))

    def test_forecast_ignores_chip_layers_and_keeps_schema(self):
        market = _market()
        chips, margin, futures = _layers(market.index)
        with patch("pipeline._fetch_twse_closed_dates", return_value=frozenset()):
            with_layers, history_a = three_day_point_forecast(
                market, chips, margin, futures=futures)
            without_layers, history_b = three_day_point_forecast(market, None, None)
        # Identical output proves chips/margin/futures no longer enter the model.
        self.assertEqual(with_layers, without_layers)
        self.assertEqual(history_a, history_b)
        self.assertEqual(with_layers["model_version"], DIRECT_RIDGE_MODEL_VERSION)
        self.assertEqual(with_layers["method"], "direct_horizon_ridge")
        self.assertEqual(with_layers["schema_version"], 2)
        self.assertEqual(
            [s["label"] for s in with_layers["sessions"]], ["D+1", "D+2", "D+3"])
        for session in with_layers["sessions"]:
            self.assertEqual(session["status"], "research")
            self.assertIsNotNone(session["forecast_close"])
        self.assertTrue(history_a)
        self.assertTrue(all(
            r["model_version"] == DIRECT_RIDGE_MODEL_VERSION for r in history_a))


if __name__ == "__main__":
    unittest.main()
