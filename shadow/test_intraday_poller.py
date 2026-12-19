#!/usr/bin/env python3
"""L1 poller 測試（Claude 子代理寫，Muse 驗證）。"""
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent))
import intraday_poller as poller  # noqa: E402

TZ = ZoneInfo("Asia/Taipei")
FORMAL = {"kind": "prediction", "record_status": "formal",
          "forecast_origin": "2026-12-21", "base_close": 38437.38,
          "pred_a_d1": 0.01, "pred_b_d1": 0.012, "pred_c_d1": 0.008,
          "pred_d_d1": 0.02, "pred_e_m1_d1": 0.025}
QUOTE = {"date": "2026-12-21", "openPrice": 38600.0, "highPrice": 38700.0,
         "lowPrice": 38550.0, "closePrice": 38650.0,
         "previousClose": 38437.38, "isClose": False}


class TestPoller(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        d = Path(self.td.name)
        self.shadow = d / "shadow_daily.jsonl"
        self.out = d / "intraday.jsonl"
        self.shadow.write_text(json.dumps(FORMAL) + "\n", encoding="utf-8")
        self.now = datetime(2026, 12, 21, 10, 3, tzinfo=TZ)

    def tearDown(self):
        self.td.cleanup()

    def poll(self, now=None, quote=None):
        return poller.poll_once(now=now or self.now, quote=quote or dict(QUOTE),
                                shadow_daily=self.shadow, out_path=self.out)

    def test_recorded_five_groups_slot_floored(self):
        res = self.poll()
        self.assertEqual(res["status"], "recorded")
        self.assertEqual(res["rows_written"], 5)
        self.assertEqual(res["ts"], "2026-12-21T10:00:00+08:00")
        rows = [json.loads(l) for l in self.out.read_text().splitlines()]
        self.assertEqual([r["group"] for r in rows], list("ABCDE"))
        self.assertTrue(all(r["record_only"] for r in rows))
        self.assertTrue(all(r["registration_effective_from"] == "2026-12-21"
                            for r in rows))

    def test_idempotent_same_slot(self):
        self.poll()
        res = self.poll()
        self.assertEqual(res["status"], "already_recorded")
        self.assertEqual(len(self.out.read_text().splitlines()), 5)

    def test_before_effective_refused(self):
        res = self.poll(now=datetime(2026, 12, 18, 10, 0, tzinfo=TZ))
        self.assertEqual(res["status"], "before_effective")
        self.assertFalse(self.out.exists())

    def test_out_of_session_and_quote_mismatch(self):
        self.assertEqual(self.poll(now=datetime(2026, 12, 21, 8, 55, tzinfo=TZ))["status"],
                         "out_of_session")
        q = dict(QUOTE, date="2026-12-18")
        self.assertEqual(self.poll(quote=q)["status"], "quote_date_mismatch")

    def test_no_formal_row_no_fabrication(self):
        self.shadow.write_text("", encoding="utf-8")
        res = self.poll()
        self.assertEqual(res["status"], "no_formal_row")
        self.assertFalse(self.out.exists())

    def test_replay_uses_shadow_preds(self):
        formal18 = dict(FORMAL, forecast_origin="2026-12-18", base_close=38267.23)
        self.shadow.write_text(json.dumps(formal18) + "\n", encoding="utf-8")
        out = Path(self.td.name) / "replay.jsonl"
        res = poller.replay(out, self.shadow)
        self.assertEqual(res["rows_written"], 5)
        rows = [json.loads(l) for l in out.read_text().splitlines()]
        self.assertTrue(all(r["replay"] for r in rows))
        self.assertEqual(rows[0]["prev_close"], 38267.23)


if __name__ == "__main__":
    unittest.main(verbosity=2)
