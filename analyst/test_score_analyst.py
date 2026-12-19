#!/usr/bin/env python3
"""score_analyst.py 測試：合成案例 + 2026-12-15~18 已知四筆實跑對照。

執行：python3 -m unittest analyst.test_score_analyst（於 taiex-signal/ 下）
或：  python3 analyst/test_score_analyst.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_analyst as sa  # noqa: E402


def rec(origin="2026-01-05", direction="偏多（非強訊號）", base=10000.0,
        rng=(10050, 10300), central=10150, size=0.25, status="analyst_judgment"):
    return {"origin_date": origin, "generated_at": f"{origin}T07:47:00+08:00",
            "status": status, "direction": direction, "credibility": "C",
            "base_close": base, "analyst_range": list(rng),
            "analyst_central": central, "position_size_mult_max": size}


class TestScoreOne(unittest.TestCase):
    def test_hit_and_cover(self):
        r = sa.score_one(rec(), {"close": 10200.0, "source": "test"})
        self.assertEqual(r["direction_result"], "hit")
        self.assertTrue(r["range_covered"])
        self.assertEqual(r["composite"], "A_direction+cover")
        self.assertAlmostEqual(r["central_error_pp"], 0.5)
        self.assertAlmostEqual(r["signed_return_pct"], 2.0)
        self.assertAlmostEqual(r["size_scaled_signed_pct"], 0.5)
        self.assertAlmostEqual(r["forgone_or_avoided_pp"], 1.5)

    def test_miss_breach_below_avoided_loss(self):
        r = sa.score_one(rec(), {"close": 9800.0, "source": "test"})
        self.assertEqual(r["direction_result"], "miss")
        self.assertEqual(r["breach_side"], "below")
        self.assertAlmostEqual(r["breach_pts"], 250.0)
        self.assertLess(r["forgone_or_avoided_pp"], 0)  # 降級避開損失
        self.assertTrue(r["downgrade_consistent_with_realized_risk"])
        self.assertEqual(r["composite"], "D_neither")

    def test_flat_is_inconclusive(self):
        r = sa.score_one(rec(), {"close": 10003.0, "source": "test"})  # +0.03%
        self.assertEqual(r["direction_result"], "inconclusive")

    def test_direction_central_mismatch_flagged(self):
        r = sa.score_one(rec(direction="偏空（非強訊號）", central=10150),
                         {"close": 10200.0, "source": "test"})
        self.assertTrue(r["direction_central_mismatch"])

    def test_strong_signal_not_downgraded(self):
        r = sa.score_one(rec(direction="偏多強訊號", size=1.0),
                         {"close": 10200.0, "source": "test"})
        self.assertFalse(r["downgraded_non_strong"])
        self.assertIsNone(r["downgrade_consistent_with_realized_risk"])


class TestLoadRecords(unittest.TestCase):
    def test_first_judgment_wins_and_non_judgment_excluded(self):
        lines = [
            rec(status="unavailable", direction=None),
            rec(central=10150),
            rec(central=10999),  # 同日第二筆：不得覆寫鎖定版
            rec(origin="2026-01-06"),
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.jsonl"
            p.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
            chosen, excluded, dups = sa.load_records(p)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(chosen[0]["analyst_central"], 10150)
        self.assertEqual(len(excluded), 1)
        self.assertEqual(len(dups), 1)

    def test_pending_when_no_actual(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.jsonl"
            p.write_text(json.dumps(rec()), encoding="utf-8")
            result = sa.score(p, {})
        self.assertEqual(result["pending_no_actual"], ["2026-01-05"])
        self.assertEqual(result["summary"]["n_scored"], 0)


class TestKnownFourDays(unittest.TestCase):
    """2026-12-15~18 實跑：數字與手算對照（見 analyst-scorer-2026-12-19.md）。"""

    @classmethod
    def setUpClass(cls):
        cls.result = sa.score(sa.DEFAULT_RECORDS, dict(sa.KNOWN_ACTUALS))
        cls.rows = {r["origin_date"]: r for r in cls.result["rows"]}
        cls.s = cls.result["summary"]

    def test_only_15_to_18_scored_14_pending(self):
        # 12/14 judgment 無內建實際值 -> pending；12/12 測試筆 -> excluded
        self.assertEqual(sorted(self.rows),
                         ["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"])
        self.assertEqual(self.result["pending_no_actual"], ["2026-12-14"])
        self.assertEqual(len(self.result["excluded_non_judgment"]), 1)

    def test_direction_3_of_4(self):
        self.assertEqual(self.s["direction"]["hits"], 3)
        self.assertEqual(self.s["direction"]["decided"], 4)
        self.assertEqual(self.rows["2026-12-16"]["direction_result"], "miss")

    def test_coverage_0_of_4(self):
        self.assertEqual(self.s["range_coverage"]["covered"], 0)
        self.assertEqual([self.rows[d]["breach_side"] for d in sorted(self.rows)],
                         ["below", "above", "above", "below"])

    def test_central_mae_worse_than_naive(self):
        e = self.s["central_error"]
        self.assertAlmostEqual(e["mae_pp"], 2.385, places=2)
        self.assertAlmostEqual(e["naive_mae_pp"], 2.216, places=2)
        self.assertGreater(e["mae_vs_naive_ratio"], 1.0)
        self.assertAlmostEqual(e["bias_pp"], -0.14, places=2)

    def test_all_downgraded_no_discrimination(self):
        g = self.s["downgrade"]
        self.assertEqual((g["n_downgraded"], g["n_strong"]), (4, 0))
        self.assertFalse(g["discrimination_estimable"])
        self.assertEqual(g["large_move_days"], 3)
        self.assertEqual(g["downgraded_days_risk_realized"], 4)

    def test_reported_returns_match_recomputed(self):
        for r in self.rows.values():
            self.assertAlmostEqual(r["actual_return_pct"],
                                   r["actual_return_pct_reported"], delta=0.01)

    def test_no_direction_central_mismatch(self):
        self.assertFalse(any(r["direction_central_mismatch"]
                             for r in self.rows.values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
