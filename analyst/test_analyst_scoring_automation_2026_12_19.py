#!/usr/bin/env python3
import copy, json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import analyst_scoring_automation_2026_12_19 as L4
import score_analyst as sa  # noqa: E402

def row(date, dres="hit", covered=True, cerr=0.1, naive=0.2):
    return {"origin_date": date, "direction_result": dres, "range_covered": covered,
            "central_error_pp": cerr, "naive_error_pp": naive}

class TestL4(unittest.TestCase):
    def test_recompute_known_4(self):
        res = L4.run(sa.DEFAULT_RECORDS, dict(sa.KNOWN_ACTUALS))
        s = res["summary"]
        self.assertEqual((s["direction"]["hits"], s["direction"]["decided"]), (3, 4))
        self.assertEqual((s["range_coverage"]["covered"], s["range_coverage"]["n"]), (0, 4))
        self.assertGreater(s["central_error"]["mae_vs_naive_ratio"], 1.0)
    def test_registration_effective_2026_12_21_old4_not_retroactive(self):
        self.assertEqual(L4.REGISTRATION["status"], "effective")
        self.assertEqual(L4.REGISTRATION["nominal_effective_from"], "2026-12-21")
        self.assertEqual(L4.REGISTRATION["nominal_coverage"], 0.70)
        res = L4.run(sa.DEFAULT_RECORDS, dict(sa.KNOWN_ACTUALS))
        cb = res["circuit_breakers"]
        self.assertEqual(cb["interval_eligible_n"], 0)  # 12/15-18 舊4筆不回套
        self.assertNotIn("interval_consecutive_miss", cb["triggered"])
        self.assertEqual(cb["action"], "none")
    def test_interval_breaker_only_after_effective(self):
        reg = copy.deepcopy(L4.REGISTRATION); reg["nominal_effective_from"] = "2027-01-01"
        rows = [row(f"2026-12-{15+i}", covered=False) for i in range(4)] + \
               [row(f"2027-01-{4+i:02d}", covered=False) for i in range(5)]
        cb = L4.evaluate_circuit_breakers(rows, [], reg)
        self.assertEqual(cb["interval_consecutive_miss_eligible"], 5)
        self.assertIn("interval_consecutive_miss", cb["triggered_shadow"])
    def test_direction_consecutive_and_rolling(self):
        rows = [row(f"2027-01-{i+1:02d}", dres="miss") for i in range(5)]
        self.assertIn("direction_consecutive_miss",
                      L4.evaluate_circuit_breakers(rows, [])["triggered_shadow"])
        rows = [row(f"2027-02-{i+1:02d}", dres="hit" if i < 7 else "miss") for i in range(20)]
        self.assertIn("direction_rolling20_low_hits",
                      L4.evaluate_circuit_breakers(rows, [])["triggered_shadow"])
    def test_central_ratio_and_pending(self):
        rows = [row(f"2027-03-{(i%28)+1:02d}", cerr=0.3, naive=0.2) for i in range(30)]
        cb = L4.evaluate_circuit_breakers(rows, ["a", "b", "c"])
        self.assertIn("central_mae_vs_naive_rolling30", cb["triggered_shadow"])
        self.assertIn("pipeline_pending_excess", cb["triggered_shadow"])
    def test_ledger_idempotent_and_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ledger.jsonl"; rows = [row("2027-01-04")]
            self.assertEqual(L4.ledger_append(p, rows)["added"], ["2027-01-04"])
            self.assertEqual(L4.ledger_append(p, rows)["skipped_idempotent"], ["2027-01-04"])
            changed = [row("2027-01-04", dres="miss")]
            out = L4.ledger_append(p, changed)
            self.assertEqual(out["conflicts_not_overwritten"], ["2027-01-04"])
            self.assertEqual(len(p.read_text().splitlines()), 1)  # 未覆寫未重複

    def test_old_direction_misses_not_counted(self):
        rows = [row(f"2026-12-{14+i}", dres="miss") for i in range(5)]  # 全在生效前
        cb = L4.evaluate_circuit_breakers(rows, [])
        self.assertEqual(cb["direction_consecutive_miss"], 0)
        self.assertEqual(cb["triggered"], [])
    def test_actual_from_quote_requires_close(self):
        q = {"data": {"date": "2026-12-21", "isClose": True,
                      "closePrice": 39000.0, "previousClose": 38437.38}}
        got = L4.actual_from_quote(q)
        self.assertEqual(got["2026-12-21"]["close"], 39000.0)
        q["data"]["isClose"] = False
        self.assertIsNone(L4.actual_from_quote(q))

if __name__ == "__main__":
    unittest.main(verbosity=2)
