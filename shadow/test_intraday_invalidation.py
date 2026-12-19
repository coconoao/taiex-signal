#!/usr/bin/env python3
"""intraday_invalidation 單元測試（Claude 子代理寫，GPT 包本地對照版）。

合成資料 + 2026-12-18 實際盤中數字情境重播（昨收 38,267.23、
高 39,409.04、低 38,131.29、13:09 檢查價 38,397.86；盤前 A 組 +1.90%）。
不連網、不需 Key。跑法：
    python3 -m unittest test_intraday_invalidation -v
    python3 -m pytest test_intraday_invalidation.py -q   # 若有 pytest
"""

import json
import unittest

from intraday_invalidation import (
    CODE_FLIP,
    CODE_GAP_RETRACE,
    CODE_ROUND,
    InvalidationConfig,
    evaluate_invalidation,
    gap_retracement_fraction,
    remaining_space,
    round_levels,
)

PREV = 38267.23  # 2026-12-17 收盤


def cond(result, code):
    return next(c for c in result.conditions if c.code == code)


class TestRemainingSpace(unittest.TestCase):
    def test_multiplicative(self):
        self.assertAlmostEqual(remaining_space(0.01, 20000, 20160),
                               1.01 / 1.008 - 1, places=12)

    def test_equivalent_to_correction_module(self):
        # 與既有 intraday_correction.remaining_space 同式，避免兩模組漂移；
        # 該模組只在本地 workspace（未進 repo），缺席時跳過並註明
        try:
            from intraday_correction import remaining_space as ref
        except ImportError:
            self.skipTest("intraday_correction 不在 repo 佈局，本地佈局才跑")
        for pred, price in [(0.019, 38397.86), (-0.02, 37500.0), (0.005, PREV)]:
            self.assertAlmostEqual(remaining_space(pred, PREV, price),
                                   ref(pred, PREV, price), places=12)

    def test_exhausted_negative(self):
        r = evaluate_invalidation(0.01, PREV, PREV * 1.012,
                                  open_price=PREV * 1.008,
                                  high_price=PREV * 1.013, low_price=PREV * 1.001)
        self.assertLess(r.aligned_remaining, 0)  # 超漲，空間吃完（本模組不判失效）
        self.assertEqual(r.alignment_status, "aligned")


class TestRoundLevels(unittest.TestCase):
    def test_long(self):
        self.assertEqual(round_levels(PREV, +1, 1000), (39000.0, 38000.0))

    def test_short(self):
        self.assertEqual(round_levels(PREV, -1, 1000), (38000.0, 39000.0))

    def test_prev_exactly_on_round(self):
        self.assertEqual(round_levels(38000.0, +1, 1000), (39000.0, 37000.0))
        self.assertEqual(round_levels(38000.0, -1, 1000), (37000.0, 39000.0))

    def test_step_500(self):
        self.assertEqual(round_levels(PREV, +1, 500), (38500.0, 38000.0))


class TestFlip(unittest.TestCase):
    def test_long_flip_black(self):
        r = evaluate_invalidation(0.019, PREV, PREV * 0.998,
                                  open_price=PREV * 1.005,
                                  high_price=PREV * 1.006, low_price=PREV * 0.997)
        self.assertTrue(cond(r, CODE_FLIP).triggered)
        self.assertEqual(r.alignment_status, "invalidated")
        self.assertIn(CODE_FLIP, r.triggered_codes)

    def test_short_flip_red(self):
        r = evaluate_invalidation(-0.015, PREV, PREV * 1.004,
                                  open_price=PREV * 0.996,
                                  high_price=PREV * 1.005, low_price=PREV * 0.995)
        self.assertTrue(cond(r, CODE_FLIP).triggered)
        self.assertIn("翻紅", cond(r, CODE_FLIP).detail)

    def test_exactly_prev_close_is_flat_not_flip(self):
        # 開平盤（無跳空可吐）、曾跌破昨收又站回平盤
        r = evaluate_invalidation(0.019, PREV, PREV,
                                  open_price=PREV,
                                  high_price=PREV * 1.003, low_price=PREV * 0.999)
        self.assertFalse(cond(r, CODE_FLIP).triggered)
        self.assertTrue(cond(r, CODE_FLIP).ever_touched)  # 曾跌破又站回
        self.assertEqual(r.alignment_status, "flat")

    def test_flip_buffer_config(self):
        cfg = InvalidationConfig(flip_buffer=0.003)
        r = evaluate_invalidation(0.019, PREV, PREV * 0.998,  # 只翻 -0.2%
                                  open_price=PREV, high_price=PREV * 1.001,
                                  low_price=PREV * 0.997, cfg=cfg)
        self.assertFalse(cond(r, CODE_FLIP).triggered)
        self.assertEqual(r.alignment_status, "against")


class TestRoundNumber(unittest.TestCase):
    def test_2026_12_18_replay(self):
        """12/18 開高走低：衝 39,409 後退回 38,397.86，39,000 站不穩。

        盤前 A 組 +1.90%。預期：未翻黑（仍 +0.34%）、整數關卡失效觸發、
        跳空回吐（無 open，用極值代理）>50% 觸發、剩餘空間仍為正
        ——證明失效旗標與剩餘空間要一起看，不能只看剩餘。
        """
        r = evaluate_invalidation(0.0190, PREV, 38397.86,
                                  high_price=39409.04, low_price=38131.29)
        self.assertFalse(cond(r, CODE_FLIP).triggered)
        self.assertTrue(cond(r, CODE_ROUND).triggered)
        self.assertEqual(r.favorable_round, 39000.0)
        self.assertEqual(r.adverse_round, 38000.0)
        self.assertEqual(r.alignment_status, "invalidated")
        self.assertGreater(r.aligned_remaining, 0)
        self.assertAlmostEqual(r.realized_return, 38397.86 / PREV - 1, places=9)
        self.assertEqual(r.gap_source, "extreme_proxy")
        self.assertTrue(cond(r, CODE_GAP_RETRACE).triggered)

    def test_adverse_breach(self):
        r = evaluate_invalidation(0.01, PREV, 37950.0,
                                  open_price=38400.0, high_price=38500.0,
                                  low_price=37900.0)
        self.assertTrue(cond(r, CODE_ROUND).triggered)  # 跌破 38,000
        self.assertIn("失守", cond(r, CODE_ROUND).detail)

    def test_holding_above_round_ok(self):
        r = evaluate_invalidation(0.03, PREV, 39100.0,
                                  open_price=38900.0, high_price=39200.0,
                                  low_price=38800.0)
        self.assertFalse(cond(r, CODE_ROUND).triggered)  # 攻克 39,000 且守住
        self.assertEqual(r.alignment_status, "aligned")

    def test_short_reclaim(self):
        # 空方：曾跌破 38,000（低 37,900）又站回 38,100 → 整數被站回
        r = evaluate_invalidation(-0.02, PREV, 38100.0,
                                  open_price=38150.0, high_price=38250.0,
                                  low_price=37900.0)
        self.assertTrue(cond(r, CODE_ROUND).triggered)
        self.assertFalse(cond(r, CODE_FLIP).triggered)  # 仍在昨收下


class TestGapRetracement(unittest.TestCase):
    def test_fraction_math(self):
        self.assertAlmostEqual(gap_retracement_fraction(0.01, 0.004, +1), 0.6)
        self.assertAlmostEqual(gap_retracement_fraction(-0.01, -0.004, -1), 0.6)
        self.assertIsNone(gap_retracement_fraction(-0.01, 0.004, +1))  # 跳空逆向
        self.assertGreater(gap_retracement_fraction(0.01, -0.002, +1), 1.0)  # 翻黑

    def test_gt_50_triggers_exact_50_does_not(self):
        base = dict(open_price=PREV * 1.01, high_price=PREV * 1.011,
                    low_price=PREV * 1.002)
        r60 = evaluate_invalidation(0.02, PREV, PREV * 1.004, **base)  # 吐 60%
        self.assertTrue(cond(r60, CODE_GAP_RETRACE).triggered)
        self.assertAlmostEqual(r60.gap_retracement, 0.6, places=9)
        r50 = evaluate_invalidation(0.02, PREV, PREV * 1.005, **base)  # 恰吐 50%
        self.assertFalse(cond(r50, CODE_GAP_RETRACE).triggered)

    def test_small_or_adverse_gap_not_applicable(self):
        r = evaluate_invalidation(0.02, PREV, PREV * 1.0005,
                                  open_price=PREV * 1.001,  # 跳空僅 +0.1%
                                  high_price=PREV * 1.002, low_price=PREV)
        self.assertFalse(cond(r, CODE_GAP_RETRACE).applicable)
        self.assertIsNone(r.gap_retracement)
        r2 = evaluate_invalidation(0.02, PREV, PREV * 1.003,
                                   open_price=PREV * 0.995,  # 開低（逆向跳空）
                                   high_price=PREV * 1.004, low_price=PREV * 0.994)
        self.assertFalse(cond(r2, CODE_GAP_RETRACE).applicable)

    def test_ever_touched_deeper_than_now(self):
        # 盤中曾吐 80%（低 +0.2%）後拉回吐 30%（現 +0.7%）：現在不失效、曾觸及
        r = evaluate_invalidation(0.02, PREV, PREV * 1.007,
                                  open_price=PREV * 1.01,
                                  high_price=PREV * 1.011, low_price=PREV * 1.002)
        c = cond(r, CODE_GAP_RETRACE)
        self.assertFalse(c.triggered)
        self.assertTrue(c.ever_touched)


class TestStatusAndGuards(unittest.TestCase):
    def test_no_edge(self):
        r = evaluate_invalidation(0.001, PREV, PREV * 0.99,
                                  open_price=PREV, high_price=PREV,
                                  low_price=PREV * 0.989)
        self.assertEqual(r.alignment_status, "no_edge")
        self.assertFalse(r.invalidated)
        self.assertEqual(r.conditions, [])

    def test_stale_overrides_status_but_keeps_conditions(self):
        r = evaluate_invalidation(0.019, PREV, PREV * 1.005,
                                  open_price=PREV * 1.004,
                                  high_price=PREV * 1.006, low_price=PREV * 1.001,
                                  source_ts=1000.0, now=1000.0 + 181)
        self.assertEqual(r.alignment_status, "stale")
        self.assertTrue(r.stale)
        self.assertEqual(len(r.conditions), 3)  # 供對帳，不可依
        r_ok = evaluate_invalidation(0.019, PREV, PREV * 1.005,
                                     open_price=PREV * 1.004,
                                     high_price=PREV * 1.006, low_price=PREV * 1.001,
                                     source_ts=1000.0, now=1000.0 + 180)
        self.assertEqual(r_ok.alignment_status, "aligned")  # =180 不 stale

    def test_aligned_clean(self):
        r = evaluate_invalidation(0.019, PREV, PREV * 1.008,
                                  open_price=PREV * 1.006,
                                  high_price=PREV * 1.009, low_price=PREV * 1.002)
        self.assertEqual(r.alignment_status, "aligned")
        self.assertEqual(r.triggered_codes, [])
        self.assertGreater(r.aligned_remaining, 0)
        self.assertAlmostEqual(r.target_price, PREV * 1.019, places=6)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            evaluate_invalidation(1.9, PREV, PREV)  # 誤傳百分比數字
        with self.assertRaises(ValueError):
            evaluate_invalidation(0.01, -1, PREV)
        with self.assertRaises(ValueError):
            evaluate_invalidation(0.01, PREV, PREV, high_price=1, low_price=2)

    def test_missing_high_low_warns(self):
        r = evaluate_invalidation(0.019, PREV, PREV * 1.005)
        self.assertTrue(any("高/低" in w for w in r.warnings))
        self.assertEqual(r.gap_source, "extreme_proxy")

    def test_json_serializable_schema(self):
        r = evaluate_invalidation(0.019, PREV, 38397.86,
                                  high_price=39409.04, low_price=38131.29)
        d = json.loads(json.dumps(r.to_dict(), ensure_ascii=False))
        for key in ("alignment_status", "invalidated", "triggered_codes",
                    "remaining_space", "aligned_remaining", "gap_retracement",
                    "favorable_round", "adverse_round", "conditions", "note"):
            self.assertIn(key, d)
        self.assertIn("不自動下單", d["note"])
        self.assertEqual({c["code"] for c in d["conditions"]},
                         {CODE_FLIP, CODE_ROUND, CODE_GAP_RETRACE})


if __name__ == "__main__":
    unittest.main()
