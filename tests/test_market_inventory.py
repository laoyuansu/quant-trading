import importlib.util
from pathlib import Path
import tempfile
import unittest

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_market_inventory.py"
spec = importlib.util.spec_from_file_location("prepare_market_inventory", SCRIPT)
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


class MarketInventoryTests(unittest.TestCase):
    def test_exchange_and_stock_type_control_inclusion(self):
        for code, kind in (("sh.900901", "1"), ("sz.200001", "1"), ("sh.510300", "5"),
                           ("sh.000001", "2"), ("sh.920001", "1"), ("sz.688001", "1")):
            self.assertIsNone(inventory.classify_security(code, kind), code)
        self.assertEqual(inventory.classify_security("bj.920001", "1"), ("BSE", "BSE"))
        self.assertEqual(inventory.classify_security("sh.688001", "1"), ("SSE", "STAR"))
        self.assertEqual(inventory.classify_security("sz.302132", "1"), ("SZSE", "CHINEXT"))

    def test_retired_and_new_stocks_are_retained_with_date_states(self):
        frame = pd.DataFrame([
            ["sz.000001", "retired", "1991-01-01", "2020-01-01", "1", "0"],
            ["sh.603001", "future IPO", "2030-01-01", "", "1", "1"],
            ["bj.920001", "unknown", "", "", "1", "1"],
        ], columns=["code", "code_name", "ipoDate", "outDate", "type", "status"])
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            accepted, rejected = inventory.prepare_inventory(frame, "2026-10-27", Path(folder))
        self.assertEqual(len(accepted), 3)
        self.assertTrue(rejected.empty)
        states = dict(zip(accepted.provider_code, accepted.listing_interval_state))
        self.assertEqual(states["sz.000001"], "delisted_by_date")
        self.assertEqual(states["sh.603001"], "not_yet_listed")
        self.assertEqual(states["bj.920001"], "unknown_dates")
        historical, _ = inventory.prepare_inventory(frame, "2019-01-01", SCRIPT.parents[1])
        retired = historical.loc[historical.provider_code.eq("sz.000001")].iloc[0]
        self.assertEqual(retired.listing_interval_state, "within_reported_listing_interval")

    def test_report_does_not_claim_complete_coverage_or_start_training(self):
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            root = Path(folder)
            (root / "data").mkdir()
            (root / "data" / "stock_basic.csv").write_text(
                "code,code_name,ipoDate,outDate,type,status\nsz.000001,test,1991-01-01,,1,1\n", encoding="utf-8")
            report = inventory.run(root, as_of="2026-10-27")
            self.assertFalse(report["complete_all_a_coverage_verified"])
            self.assertFalse(report["full_market_training_started"])
            self.assertTrue((root / "data" / "market_inventory" / "securities.csv").exists())
            self.assertEqual(report["exchanges"][2]["candidate_securities"], 0)


if __name__ == "__main__":
    unittest.main()
