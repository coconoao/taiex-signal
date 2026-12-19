#!/usr/bin/env python3
"""L1 盤中失效 shadow harness 測試（unittest，pytest 相容）。"""
import json
import unittest

from intraday_invalidation_shadow import (
    CRITERIA, REGISTRATION, SCHEMA, effective_triggered_codes, make_shadow_row,
    replay_2026_12_18, score_snapshots, user_message,
)

PREV = 38267.23
# 12/18 五組盤前 pred d1（records ddaa2c6 formal 列）
PRED_1218 = {"A": 0.018957026190237296, "B": 0.020143181927861617,
             "C": 0.015857390030938587, "D": 0.032902060781347546,
             "E": 0.038032896797115225}


def row(origin="2026-12-22", group="A", ts="2026-12-22T09:05:00+08:00",
        pred=0.02, prev=100.0, price=101.0, open_=100.8, high=101.2,
        low=100.5, age=10):
    return make_shadow_row(origin=origin, group=group, ts=ts,
                           pred_return=pred, prev_close=prev, price=price,
                           open_price=open_, high_price=high,
                           low_price=low, data_age_sec=age)


class TestMakeRow(unittest.TestCase):
    def test_schema_and_config_echo(self):
        r = row()
        self.assertEqual(r["schema"], SCHEMA)
        self.assertEqual(r["config"]["round_step"], 1000.0)
        self.assertEqual(r["config"]["gap_retrace_threshold"], 0.50)
        json.dumps(r)  # JSON 可序列化

    def test_aligned_not_invalidated(self):
        r = row()
        self.assertEqual(r["alignment_status"], "aligned")
        self.assertFalse(r["invalidated"])
        self.assertEqual(r["triggered_codes"], [])

    def test_flip_triggers_invalidated(self):
        r = row(price=99.0, low=98.9)
        self.assertEqual(r["alignment_status"], "invalidated")
        self.assertIn("flip_against_prev_close", r["triggered_codes"])
        self.assertTrue(r["invalidated"])

    def test_gap_proxy_is_provisional_not_formal(self):
        # 無 open、高點代理跳空、現價吐回過半但未翻黑/未失守整數：
        # prev 38267.23、高 39000、現 38600（仍在昨收上、未攻克 39000? 恰等於）
        r = make_shadow_row(origin="2026-12-22", group="A",
                            ts="2026-12-22T10:00:00+08:00", pred_return=0.02,
                            prev_close=PREV, price=38500.0, open_price=None,
                            high_price=38900.0, low_price=38300.0)
        self.assertEqual(r["gap_source"], "extreme_proxy")
        self.assertIn("gap_retracement_gt_50pct", r["provisional_codes"])
        self.assertNotIn("gap_retracement_gt_50pct", r["triggered_codes"])

    def test_gap_open_is_formal(self):
        r = make_shadow_row(origin="2026-12-22", group="A",
                            ts="2026-12-22T10:00:00+08:00", pred_return=0.02,
                            prev_close=100.0, price=100.2, open_price=101.0,
                            high_price=101.1, low_price=100.1)
        self.assertIn("gap_retracement_gt_50pct", r["triggered_codes"])

    def test_stale_row_not_invalidated(self):
        r = row(price=99.0, low=98.9, age=999)
        self.assertEqual(r["alignment_status"], "stale")
        self.assertFalse(r["invalidated"])  # 條件有算、但不算觸發事件

    def test_no_edge(self):
        r = row(pred=0.001, price=99.0, low=98.9)
        self.assertEqual(r["alignment_status"], "no_edge")
        self.assertFalse(r["invalidated"])

    def test_bad_group_raises(self):
        with self.assertRaises(ValueError):
            row(group="Z")

    def test_user_message_no_reverse_wording(self):
        for status in ("invalidated", "aligned", "against", "flat",
                       "no_edge", "stale"):
            msg = user_message(status, [])
            for banned in ("反手", "做空", "做多", "放空", "追價買"):
                self.assertNotIn(banned, msg)
        self.assertIn("勿依原方向追價", user_message("invalidated", []))

    def test_effective_codes_filter(self):
        d = {"triggered_codes": ["gap_retracement_gt_50pct", "round_number_lost"],
             "gap_source": "extreme_proxy"}
        self.assertEqual(effective_triggered_codes(d), ["round_number_lost"])
        d["gap_source"] = "open"
        self.assertEqual(len(effective_triggered_codes(d)), 2)


class TestReplay1218(unittest.TestCase):
    def test_all_groups_invalidated(self):
        rows = replay_2026_12_18(PRED_1218)
        self.assertEqual(len(rows), 5)
        for r in rows:
            self.assertEqual(r["alignment_status"], "invalidated", r["group"])
            self.assertTrue(r["invalidated"])
            self.assertIn("round_number_lost", r["triggered_codes"])
            self.assertIn("gap_retracement_gt_50pct", r["provisional_codes"])
            self.assertIn("flip_against_prev_close", r["ever_touched_codes"])
            self.assertNotIn("flip_against_prev_close", r["triggered_codes"])
            self.assertNotIn("反手", r["user_message"])


class TestScoring(unittest.TestCase):
    def test_first_trigger_only_counts_once(self):
        rows = [row(ts="2026-12-22T09:05:00+08:00", price=99.0, low=98.9),
                row(ts="2026-12-22T09:10:00+08:00", price=98.0, low=97.9),
                row(ts="2026-12-22T09:15:00+08:00", price=97.0, low=96.9)]
        s = score_snapshots(rows, {"2026-12-22": 96.0})
        self.assertEqual(s["triggered"]["n"], 1)
        ev = s["events"][0]
        self.assertEqual(ev["first_trigger_ts"], "2026-12-22T09:05:00+08:00")
        self.assertAlmostEqual(ev["remaining_ret"], 96.0 / 99.0 - 1)
        self.assertFalse(ev["continuation"])
        self.assertFalse(ev["false_trigger"])

    def test_false_trigger_definition(self):
        # 翻黑觸發後拉回、收盤同向且剩餘段同向 -> 假觸發
        rows = [row(price=99.5, low=99.4)]
        s = score_snapshots(rows, {"2026-12-22": 101.0})
        ev = s["events"][0]
        self.assertTrue(ev["continuation"])
        self.assertTrue(ev["close_aligned"])
        self.assertTrue(ev["false_trigger"])
        self.assertEqual(s["triggered"]["false_trigger"], 1.0)

    def test_control_checkpoint_0905(self):
        rows = [row(ts="2026-12-22T09:00:00+08:00", price=100.8),
                row(ts="2026-12-22T09:05:00+08:00", price=101.0),
                row(ts="2026-12-22T10:00:00+08:00", price=101.5, high=101.6)]
        s = score_snapshots(rows, {"2026-12-22": 102.0})
        self.assertEqual(s["control"]["n"], 1)
        self.assertEqual(s["controls"][0]["checkpoint_price"], 101.0)
        self.assertAlmostEqual(s["controls"][0]["remaining_ret"],
                               102.0 / 101.0 - 1)

    def test_short_side_aligned_remaining(self):
        # 預測空、翻紅觸發、收盤續漲 -> 同向剩餘為負（旗標正確）
        rows = [row(pred=-0.02, price=101.0, open_=99.2, high=101.2, low=99.0)]
        s = score_snapshots(rows, {"2026-12-22": 102.0})
        ev = s["events"][0]
        self.assertEqual(ev["direction"], -1)
        self.assertLess(ev["aligned_remaining_ret"], 0)
        self.assertFalse(ev["false_trigger"])

    def test_missing_close_pending_not_scored(self):
        s = score_snapshots([row(price=99.0, low=98.9)], {})
        self.assertEqual(s["triggered"]["n"], 0)
        self.assertEqual(len(s["pending"]), 1)

    def test_duplicate_and_out_of_session_excluded(self):
        r = row(price=99.0, low=98.9)
        early = row(ts="2026-12-22T08:55:00+08:00", price=99.0, low=98.9)
        s = score_snapshots([r, dict(r), early], {"2026-12-22": 98.0})
        self.assertEqual(s["excluded_rows"]["duplicate"], 1)
        self.assertEqual(s["excluded_rows"]["out_of_session"], 1)
        self.assertEqual(s["triggered"]["n"], 1)

    def test_stale_rows_do_not_trigger(self):
        rows = [row(price=99.0, low=98.9, age=999),
                row(ts="2026-12-22T09:10:00+08:00", price=101.0)]
        s = score_snapshots(rows, {"2026-12-22": 101.5})
        self.assertEqual(s["triggered"]["n"], 0)
        self.assertEqual(s["control"]["n"], 1)
        self.assertEqual(s["excluded_rows"]["stale_or_no_edge"], 1)

    def test_by_code_and_group(self):
        rows = [row(group="A", price=99.0, low=98.9),
                row(group="B", price=99.0, low=98.9)]
        s = score_snapshots(rows, {"2026-12-22": 98.0})
        self.assertEqual(s["by_code"]["flip_against_prev_close"]["n"], 2)
        self.assertEqual(s["by_group"]["A"]["triggered"]["n"], 1)
        self.assertEqual(s["by_group"]["E"]["triggered"]["n"], 0)

    def test_verdict_insufficient_small_sample(self):
        s = score_snapshots([row(price=99.0, low=98.9)],
                            {"2026-12-22": 98.0})
        self.assertEqual(s["verdict"]["status"], "INSUFFICIENT")
        self.assertIn(str(CRITERIA["min_trading_days"]),
                      s["verdict"]["reason"])

    def test_verdict_go_synthetic_large(self):
        # 合成 60 日：觸發組剩餘段系統性逆向、對照組同向 -> GO
        rows, closes = [], {}
        for i in range(60):
            origin = f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}"
            closes[origin] = 100.0
            rows.append(row(origin=origin, group="A",
                            ts=f"{origin}T09:05:00+08:00",
                            price=99.0, low=98.9))          # 觸發、收 100
            # 對照：預測空且同向（99<昨收100）、未觸發，收98同向剩餘 +1.01%
            rows.append(row(origin=origin, group="B", pred=-0.02,
                            ts=f"{origin}T09:05:00+08:00",
                            price=99.0, open_=99.2, high=99.5, low=98.9))
            closes[origin] = 98.0  # 觸發組（多）同向剩餘 -1.01%，差 -2.02pp
        s = score_snapshots(rows, closes)
        self.assertEqual(s["triggered"]["n"], 60)
        self.assertEqual(s["verdict"]["status"], "GO")
        self.assertLess(s["verdict"]["cluster_bootstrap_ci95_pp"][1], 0)

    def test_verdict_no_go_when_trigger_continues(self):
        rows, closes = [], {}
        for i in range(60):
            origin = f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}"
            closes[origin] = 102.0
            rows.append(row(origin=origin, group="A",
                            ts=f"{origin}T09:05:00+08:00",
                            price=99.0, low=98.9))   # 假觸發、續漲
            rows.append(row(origin=origin, group="B",
                            ts=f"{origin}T09:05:00+08:00",
                            price=101.0))
        s = score_snapshots(rows, closes)
        # 登記熔斷：>=30 事件且假觸發率 100% > 60%，提前降級（不等判定）
        self.assertEqual(s["verdict"]["status"], "CIRCUIT_BREAKER_DOWNGRADE")
        self.assertEqual(s["triggered"]["false_trigger"], 1.0)

    def test_registration_effective_record_only(self):
        self.assertEqual(REGISTRATION["status"], "effective")
        self.assertEqual(REGISTRATION["effective_from"], "2026-12-21")
        self.assertFalse(REGISTRATION["veto_premarket_signal"])
        self.assertFalse(REGISTRATION["display_on_dashboard"])
        r = row()
        self.assertTrue(r["record_only"])
        self.assertEqual(r["registration_effective_from"], "2026-12-21")

    def test_empty_rows(self):
        s = score_snapshots([], {})
        self.assertEqual(s["triggered"]["n"], 0)
        self.assertIsNone(s["triggered"]["mean_aligned_remaining_pp"])
        self.assertEqual(s["verdict"]["status"], "INSUFFICIENT")


if __name__ == "__main__":
    unittest.main()
