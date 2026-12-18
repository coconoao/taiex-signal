"""E6: chips/margin/futures group shrinkage x16 penalty in direct Ridge."""
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import pipeline


def group_penalty_ridge_predict(Xtr, ytr, Xte, alpha=25.0, k=16.0):
    """Reference implementation from next_experiments.py ridge_group()."""
    sc = StandardScaler().fit(Xtr)
    Z, Zt = sc.transform(Xtr), sc.transform(Xte)
    ym = ytr.mean()
    p = np.array([k if c.startswith(pipeline.DIRECT_RIDGE_SHRUNK_PREFIXES)
                  else 1.0 for c in Xtr.columns])
    coef = np.linalg.solve(Z.T @ Z + alpha * np.diag(p), Z.T @ (ytr - ym))
    return ym + Zt @ coef


class ChipsShrinkageTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        cols = (["國際:SOX", "區域:N225", "本地:當日漲跌"]
                + ["籌碼:外資買賣超", "信用:融資餘額5日變化",
                   "期貨:外資淨未平倉5日變化"])
        self.X = pd.DataFrame(rng.normal(size=(300, len(cols))), columns=cols)
        self.y = self.X.values @ np.array([.01, .005, .02, .01, -.01, .008]) \
            + rng.normal(scale=.01, size=300)

    def test_equivalent_to_group_penalty_16(self):
        est = pipeline.direct_ridge_estimator().fit(self.X.iloc[:250], self.y[:250])
        got = est.predict(self.X.iloc[250:])
        want = group_penalty_ridge_predict(
            self.X.iloc[:250], self.y[:250], self.X.iloc[250:])
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-10)

    def test_shrinks_chips_coefficients_vs_plain_ridge(self):
        plain = make_pipeline(StandardScaler(), Ridge(alpha=25.0)).fit(self.X, self.y)
        shrunk = pipeline.direct_ridge_estimator().fit(self.X, self.y)
        mask = shrunk.shrinkage_.shrunk_mask_
        self.assertEqual(int(mask.sum()), 3)
        # effective coefficients on standardized scale
        plain_coef = plain[-1].coef_
        eff_coef = shrunk.ridge_.coef_ * np.where(mask, 0.25, 1.0)
        self.assertLess(np.abs(eff_coef[mask]).sum(),
                        np.abs(plain_coef[mask]).sum())

    def test_model_version_and_schema_unchanged(self):
        self.assertEqual(pipeline.DIRECT_RIDGE_MODEL_VERSION,
                         "ridge-direct-3session-v3-chips-shrink16")
        self.assertEqual(pipeline.DIRECT_RIDGE_SHRINK_SCALE, 0.25)


if __name__ == "__main__":
    unittest.main()
