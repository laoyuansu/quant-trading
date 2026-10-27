import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from quant_stock import data, universe


class DataLayerTests(unittest.TestCase):
    def setUp(self):
        task_tmp = data.PROJECT_ROOT / ".tmp"
        task_tmp.mkdir(exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=task_tmp)
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def frame(self, symbol="000001", close=10.0):
        return pd.DataFrame({
            "symbol": [symbol, symbol], "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "open": [10.0, 10.0], "high": [11.0, 11.0], "low": [9.0, 9.0],
            "close": [close, close], "volume": [1000, 0], "tradestatus": [1, 0],
            "is_st": [0, 1], "raw_close": [20.0, 20.0], "raw_open": [20.0, 20.0],
        })

    def test_normalization_keeps_historical_trading_and_st_status(self):
        raw = self.frame().drop(columns="is_st").assign(isST=[0, 1], preclose=[10, 10], adjustflag=[2, 2])
        normalized = data.normalize_daily_frame(raw, "sz.000001")
        self.assertEqual(normalized["symbol"].unique().tolist(), ["000001"])
        self.assertEqual(normalized["tradestatus"].tolist(), [1, 0])
        self.assertEqual(normalized["is_st"].tolist(), [0, 1])
        self.assertIn("preclose", normalized)

    def test_selected_symbols_and_date_range_exclude_unrelated_cached_files(self):
        self.frame("000001").to_parquet(self.root / "000001_daily.parquet", index=False)
        self.frame("600000").to_parquet(self.root / "600000_daily.parquet", index=False)
        panel = data.load_panel(self.root, symbols=["000001"], start_date="2024-01-03", end_date="2024-01-03")
        self.assertEqual(len(panel), 1)
        self.assertEqual(panel.iloc[0]["symbol"], "000001")
        self.assertEqual(panel.iloc[0]["date"], pd.Timestamp("2024-01-03"))

    def test_replacement_preserves_previous_data_and_manifest_version(self):
        raw_dir = self.root / "raw"
        path = data._save_daily(self.frame(), "000001", "baostock", "qfq", raw_dir, "2024-01-02", "2024-01-03")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        data._save_daily(self.frame(close=12), "000001", "baostock", "qfq", raw_dir, "2024-01-02", "2024-01-03")
        original = self.root / "snapshots" / digest / path.name
        self.assertEqual(pd.read_parquet(original)["close"].iloc[0], 10)
        self.assertEqual(pd.read_parquet(path)["close"].iloc[0], 12)
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["files"]["000001"]["raw_price_rows"], 2)
        self.assertTrue(list((self.root / "snapshots" / "metadata").glob("*/manifest.json")))

    def test_quality_detects_file_changed_after_download(self):
        path = data._save_daily(self.frame(), "000001", "baostock", "qfq", self.root / "raw", "2024-01-02", "2024-01-03")
        self.frame(close=99).to_parquet(path, index=False)
        quality = data.data_quality_summary(self.root)
        self.assertEqual(quality["coverage"]["hash_mismatches"], ["000001"])
        self.assertFalse(quality["source_verified"])

    def test_historical_selection_does_not_drop_later_delisted_stocks(self):
        members = pd.DataFrame({"updateDate": ["2015-01-05"] * 2, "code": ["sz.000002", "sz.000001"], "code_name": ["B", "A"]})
        basic = pd.DataFrame({"code": ["sz.000001", "sz.000002"], "ipoDate": ["1991-01-01"] * 2,
                              "outDate": ["2016-01-01", ""], "type": ["1", "1"], "status": ["0", "1"]})
        with patch.object(universe, "PROJECT_ROOT", self.root), patch.object(universe.bs, "login") as login, \
             patch.object(universe.bs, "logout"), patch.object(universe.bs, "query_hs300_stocks"), \
             patch.object(universe.bs, "query_stock_basic"), patch.object(universe, "result_frame", side_effect=[members, basic]):
            login.return_value.error_code = "0"
            cohort = universe.fetch_historical_cohort(limit=1, download=False)
        self.assertEqual(cohort["selected_symbols"], ["000001"])
        self.assertEqual(cohort["delisted_selected"], ["000001"])
        self.assertEqual(cohort["type"], "fixed_historical_cohort")

    def test_future_membership_snapshot_is_rejected(self):
        members = pd.DataFrame({"updateDate": ["2026-10-26"], "code": ["sz.000001"], "code_name": ["A"]})
        with patch.object(universe.bs, "login") as login, patch.object(universe.bs, "logout"), \
             patch.object(universe.bs, "query_hs300_stocks"), patch.object(universe, "result_frame", return_value=members):
            login.return_value.error_code = "0"
            with self.assertRaisesRegex(ValueError, "Historical membership"):
                universe.fetch_historical_cohort(as_of="2015-01-05", download=False)

    def test_next_trade_uses_provider_calendar_and_never_extrapolates(self):
        path = self.root / "calendar.csv"
        pd.DataFrame({"date": ["2024-10-01", "2024-10-07", "2024-10-08"], "is_trading_day": [0, 0, 1]}).to_csv(path, index=False)
        self.assertEqual(universe.next_trading_date("2024-09-30", path), pd.Timestamp("2024-10-08"))
        self.assertIsNone(universe.next_trading_date("2024-10-08", path))

    def test_closed_upstream_socket_raises_instead_of_infinite_receive_loop(self):
        class ClosedSocket:
            def settimeout(self, seconds):
                pass
            def recv(self, size):
                return b""
        guarded = data._GuardedSocket(ClosedSocket(), 45)
        with self.assertRaisesRegex(ConnectionError, "closed the connection"):
            guarded.recv(8192)

    def test_failed_pagination_cannot_silently_accept_a_full_partial_page(self):
        class InterruptedPage:
            error_code, error_msg, fields, per_page_count = "0", "success", ["date"], 2
            data = [["2024-01-02"], ["2024-01-03"]]
            cursor = 0
            def next(self):
                return self.cursor < len(self.data)
            def get_row_data(self):
                value = self.data[self.cursor]
                self.cursor += 1
                return value
        with self.assertRaisesRegex(ConnectionError, "completeness is unknown"):
            data.result_frame(InterruptedPage())


if __name__ == "__main__":
    unittest.main()
