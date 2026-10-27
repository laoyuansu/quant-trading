"""The daily routine must leave evidence that it ran, not just run.

The failure this guards against is not a crash — a crash is loud. It is the
quiet case: the script exits 0 having done nothing, the ledger stops growing,
and nobody notices for weeks because nothing anywhere says "no fill happened
today". Every stage therefore reports what it changed, including when the
answer is nothing.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

import importlib.util

WORKSPACE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("daily_run", WORKSPACE / "scripts" / "daily_run.py")
daily_run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(daily_run)


class LedgerStateTests(unittest.TestCase):
    def test_missing_ledger_reports_zeros_not_an_error(self):
        """A first run has no ledger; that is a state, not a failure."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(daily_run, "ORDERS", root / "orders.csv"), \
                 patch.object(daily_run, "FILLS", root / "fills.csv"):
                self.assertEqual(daily_run._ledger_state(),
                                 {"orders": 0, "fills": 0, "settled": 0, "pending": 0})

    def test_settled_and_pending_are_counted_separately(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            fills = pd.DataFrame({
                "order_id": ["a", "b", "c"],
                "status": ["已回填", "已回填", "等待入场日行情"],
            })
            fills.to_csv(root / "fills.csv", index=False, encoding="utf-8-sig")
            with patch.object(daily_run, "ORDERS", root / "orders.csv"), \
                 patch.object(daily_run, "FILLS", root / "fills.csv"):
                state = daily_run._ledger_state()
            self.assertEqual(state["fills"], 3)
            self.assertEqual(state["settled"], 2)
            self.assertEqual(state["pending"], 1)


class StageReportTests(unittest.TestCase):
    def test_settle_reports_zero_when_nothing_was_ready(self):
        """The "行情还没到" day must say so, not report silent success."""
        before = {"orders": 10, "fills": 10, "settled": 0, "pending": 10}
        after = dict(before)
        calls = []

        def fake_settle(config):
            calls.append(config)
            return pd.DataFrame()

        with patch.object(daily_run, "settle_orders", fake_settle), \
             patch.object(daily_run, "_ledger_state", side_effect=[before, after]):
            report = daily_run.step_settle({})
        self.assertEqual(calls, [{}])
        self.assertEqual(report["newly_settled"], 0)
        self.assertEqual(report["pending_after"], 10)

    def test_settle_reports_the_increment(self):
        before = {"orders": 10, "fills": 10, "settled": 0, "pending": 10}
        after = {"orders": 10, "fills": 10, "settled": 10, "pending": 0}
        with patch.object(daily_run, "settle_orders", lambda config: pd.DataFrame()), \
             patch.object(daily_run, "_ledger_state", side_effect=[before, after]):
            report = daily_run.step_settle({})
        self.assertEqual(report["newly_settled"], 10)
        self.assertEqual(report["pending_after"], 0)

    def test_orders_reports_whether_anything_was_recorded(self):
        """A non-rebalance day returns the existing plan and records nothing."""
        before = {"orders": 10, "fills": 10, "settled": 0, "pending": 10}
        existing = pd.DataFrame({"order_id": [f"o{i}" for i in range(10)]})
        with patch.object(daily_run, "record_orders", lambda config: existing), \
             patch.object(daily_run, "_ledger_state", side_effect=[before, dict(before)]):
            report = daily_run.step_orders({})
        self.assertFalse(report["recorded_now"])
        self.assertEqual(report["rows_returned"], 10)


class FailureRecordingTests(unittest.TestCase):
    def test_a_failed_stage_is_written_with_the_error(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "runs.jsonl"
            with patch.object(daily_run, "RUN_LOG", log), \
                 patch.object(daily_run, "_load_config", lambda: {}), \
                 patch.object(daily_run, "step_fetch", side_effect=RuntimeError("源站超时")):
                code = daily_run.main()
            self.assertEqual(code, 1)
            record = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
            self.assertFalse(record["ok"])
            self.assertIn("源站超时", record["error"])

    def test_a_successful_run_appends_one_line_per_run(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "runs.jsonl"
            clean = {"orders": 0, "fills": 0, "settled": 0, "pending": 0}
            with patch.object(daily_run, "RUN_LOG", log), \
                 patch.object(daily_run, "_load_config", lambda: {}), \
                 patch.object(daily_run, "_ledger_state", lambda: clean), \
                 patch.object(daily_run, "step_fetch", lambda config: {"saved": 57, "failed": 0}), \
                 patch.object(daily_run, "step_predict", lambda config: {"signal_date": "2026-10-27"}), \
                 patch.object(daily_run, "step_settle", lambda config: {"newly_settled": 0}), \
                 patch.object(daily_run, "step_orders", lambda config: {"recorded_now": False}):
                self.assertEqual(daily_run.main(), 0)
                self.assertEqual(daily_run.main(), 0)
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            record = json.loads(lines[0])
            self.assertTrue(record["ok"])
            self.assertEqual(record["stages"]["fetch"]["saved"], 57)
            self.assertIn("started_at", record)
            self.assertIn("finished_at", record)


class StaleSymbolTests(unittest.TestCase):
    """A name that stopped updating looks healthy to a session-to-session check."""

    def _write(self, folder: Path, symbol: str, dates: list[str]):
        pd.DataFrame({"symbol": symbol, "date": pd.to_datetime(dates),
                      "close": 10.0}).to_parquet(folder / f"{symbol}_daily.parquet")

    def test_a_symbol_stuck_weeks_ago_is_reported(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self._write(root, "000001", ["2026-10-27"])
            self._write(root, "000002", ["2026-10-27"])
            # Ten business days behind: still has rows, so nothing looks missing.
            self._write(root, "000003", ["2026-10-13"])
            with patch.object(daily_run, "DEFAULT_RAW_DIR", root), \
                 patch.object(daily_run, "_delisted_symbols", lambda: set()):
                stale = daily_run._stale_symbols(["000001", "000002", "000003"])
            self.assertEqual([item["symbol"] for item in stale], ["000003"])
            self.assertGreater(stale[0]["lag_sessions"], 5)
            self.assertFalse(stale[0]["delisted"])

    def test_a_symbol_a_session_or_two_behind_is_left_to_the_coverage_check(self):
        """Two sessions is a subscription, not a stalled feed; don't cry wolf."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self._write(root, "000001", ["2026-10-27"])
            self._write(root, "000002", ["2026-10-23"])
            with patch.object(daily_run, "DEFAULT_RAW_DIR", root), \
                 patch.object(daily_run, "_delisted_symbols", lambda: set()):
                self.assertEqual(daily_run._stale_symbols(["000001", "000002"]), [])

    def test_delisted_names_are_marked_so_daily_noise_is_avoided(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self._write(root, "000001", ["2026-10-27"])
            self._write(root, "000024", ["2015-12-30"])
            with patch.object(daily_run, "DEFAULT_RAW_DIR", root), \
                 patch.object(daily_run, "_delisted_symbols", lambda: {"000024"}):
                stale = daily_run._stale_symbols(["000001", "000024"])
            self.assertEqual(len(stale), 1)
            self.assertTrue(stale[0]["delisted"])

    def test_current_symbols_are_not_reported(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for symbol in ("000001", "000002"):
                self._write(root, symbol, ["2026-10-27"])
            with patch.object(daily_run, "DEFAULT_RAW_DIR", root):
                self.assertEqual(daily_run._stale_symbols(["000001", "000002"]), [])

    def test_failed_request_with_current_file_is_not_called_stale(self):
        """A late failure does not un-download an earlier successful run.

        The three symbols that failed on 2026-10-28 had all carried the newest
        session already, so counting failures as staleness would have raised a
        false alarm every morning.
        """
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self._write(root, "000001", ["2026-10-27"])
            self._write(root, "000651", ["2026-10-27"])   # failed, but current
            with patch.object(daily_run, "DEFAULT_RAW_DIR", root):
                stale = daily_run._stale_symbols(["000001", "000651"])
            self.assertEqual(stale, [])


class CoverageGuardTests(unittest.TestCase):
    def test_predict_refuses_a_partial_cross_section(self):
        """Half a download is a different strategy, so the run must stop."""
        panel = pd.DataFrame({
            "symbol": ["000001", "000002", "000001"],
            "date": pd.to_datetime(["2026-10-24", "2026-10-24", "2026-10-27"]),
            "close": [10.0, 20.0, 11.0],
        })
        config = {"research": {"universe": "configured"}, "symbols": ["000001", "000002"]}
        with patch.object(daily_run, "research_panel", lambda cfg: (panel, {})), \
             patch.object(daily_run, "generate_latest", lambda cfg: pd.DataFrame()):
            with self.assertRaises(RuntimeError) as caught:
                daily_run.step_predict(config)
        message = str(caught.exception)
        # The name that traded yesterday but has no bar today is the gap.
        self.assertIn("000002", message)
        # The name that does have a bar today must not be reported as missing.
        self.assertNotIn("000001", message)


if __name__ == "__main__":
    unittest.main()
