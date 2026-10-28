from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant_stock import paper


class ExecutionCostTests(unittest.TestCase):
    def test_buy_cost_sign_is_open_above_vwap(self):
        # A buy filled at the open is worse than the day's average when the open
        # is the higher price, so the recorded cost must be positive.
        opening, vwap = 10.10, 10.00
        buy = (opening / vwap - 1) * 10_000
        sell = -buy
        self.assertGreater(buy, 0)
        self.assertLess(sell, 0)
        self.assertAlmostEqual(buy, -sell)

    def test_summary_reports_interval_and_refuses_thin_samples(self):
        path = paper.LEDGER / "_test_fills.csv"
        rows = pd.DataFrame({
            "order_id": [f"id{i}" for i in range(5)],
            "symbol": "000001", "side": "buy",
            "open_vs_vwap_bps": [1.0, 2.0, 3.0, 4.0, 5.0],
            "status": "已回填",
        })
        paper.LEDGER.mkdir(parents=True, exist_ok=True)
        rows.to_csv(path, index=False, encoding="utf-8-sig")
        try:
            report = paper.summarise(fills_path=path)
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(report["n"], 5)
        self.assertAlmostEqual(report["mean_bps"], 3.0)
        # Five observations cannot support a distributional claim.
        self.assertIn("样本不足", report["status"])
        # The report must never present this as a real slippage measurement.
        self.assertIn("不是真实滑点", report["interpretation"])

    def test_unfilled_rows_are_excluded_from_the_estimate(self):
        path = paper.LEDGER / "_test_partial.csv"
        rows = pd.DataFrame({
            "order_id": [f"id{i}" for i in range(4)],
            "symbol": "000001", "side": "buy",
            "open_vs_vwap_bps": [10.0, 10.0, np.nan, np.nan],
            "status": ["已回填", "已回填", "等待入场日行情", "等待入场日行情"],
        })
        paper.LEDGER.mkdir(parents=True, exist_ok=True)
        rows.to_csv(path, index=False, encoding="utf-8-sig")
        try:
            report = paper.summarise(fills_path=path)
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(report["n"], 2)
        self.assertAlmostEqual(report["mean_bps"], 10.0)

    def test_missing_reference_price_does_not_become_zero_cost(self):
        path = paper.LEDGER / "_test_empty.csv"
        rows = pd.DataFrame({
            "order_id": ["id0"], "symbol": "000001", "side": "buy",
            "open_vs_vwap_bps": [np.nan], "status": ["缺少执行日期"],
        })
        paper.LEDGER.mkdir(parents=True, exist_ok=True)
        rows.to_csv(path, index=False, encoding="utf-8-sig")
        try:
            report = paper.summarise(fills_path=path)
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(report["status"], "数据不足")
        self.assertEqual(report["n"], 0)


class PositionLogTests(unittest.TestCase):
    def _log(self, rows: list[dict]) -> Path:
        path = paper.LEDGER / "_test_positions.csv"
        paper.LEDGER.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def test_open_then_close_leaves_nothing_held(self):
        path = self._log([
            {"order_id": "a", "entry_date": "2026-01-05", "symbol": "000001", "event": "OPEN", "side": "buy"},
            {"order_id": "b", "entry_date": "2026-01-15", "symbol": "000001", "event": "CLOSE", "side": "sell"},
        ])
        try:
            self.assertEqual(paper.current_positions(path), {})
        finally:
            path.unlink(missing_ok=True)

    def test_closed_name_is_not_resurrected_by_an_older_open(self):
        path = self._log([
            {"order_id": "a", "entry_date": "2026-01-05", "symbol": "000001", "event": "OPEN", "side": "buy"},
            {"order_id": "b", "entry_date": "2026-01-15", "symbol": "000001", "event": "CLOSE", "side": "sell"},
            {"order_id": "c", "entry_date": "2026-01-20", "symbol": "000002", "event": "OPEN", "side": "buy"},
        ])
        try:
            held = paper.current_positions(path)
        finally:
            path.unlink(missing_ok=True)
        self.assertNotIn("000001", held)
        self.assertIn("000002", held)
        # The surviving position must keep the price paid for it, not the close.
        self.assertEqual(str(held["000002"]["entry_date"].date()), "2026-01-20")

    def test_events_are_ordered_by_date_not_by_file_order(self):
        path = self._log([
            {"order_id": "b", "entry_date": "2026-01-15", "symbol": "000001", "event": "CLOSE", "side": "sell"},
            {"order_id": "a", "entry_date": "2026-01-05", "symbol": "000001", "event": "OPEN", "side": "buy"},
        ])
        try:
            self.assertEqual(paper.current_positions(path), {})
        finally:
            path.unlink(missing_ok=True)

    def test_missing_log_means_nothing_held(self):
        path = paper.LEDGER / "_test_absent.csv"
        path.unlink(missing_ok=True)
        self.assertEqual(paper.current_positions(path), {})

    def test_reopening_a_name_keeps_the_latest_entry(self):
        path = self._log([
            {"order_id": "a", "entry_date": "2026-01-05", "symbol": "000001", "event": "OPEN", "side": "buy"},
            {"order_id": "b", "entry_date": "2026-01-15", "symbol": "000001", "event": "CLOSE", "side": "sell"},
            {"order_id": "c", "entry_date": "2026-02-02", "symbol": "000001", "event": "OPEN", "side": "buy"},
        ])
        try:
            held = paper.current_positions(path)
        finally:
            path.unlink(missing_ok=True)
        self.assertIn("000001", held)
        self.assertEqual(str(held["000001"]["entry_date"].date()), "2026-02-02")


class HorizonSelectionTests(unittest.TestCase):
    """The ledger must shadow the best horizon, not whatever the summary calls main."""

    def _summary(self, payload: dict) -> Path:
        root = paper.PROJECT_ROOT / ".tmp"
        root.mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(dir=root))
        self.addCleanup(shutil.rmtree, directory, True)
        (directory / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
        return directory

    def test_best_net_excess_wins_over_the_primary_label(self):
        # run_research hardcodes main to the 5-day experiment, so summary.metrics
        # says 5 even when the 10-day strategy is far better. Following that
        # field is what made the ledger record 5-day names.
        directory = self._summary({
            "selected_experiment": "lightgbm31_h5",
            "metrics": {"experiment_id": "lightgbm31_h5", "horizon": 5},
            "selected_by_horizon": {
                "5": {"experiment_id": "lightgbm31_h5", "horizon": 5, "excess_total_return": 0.0168},
                "10": {"experiment_id": "lightgbm15_h10", "horizon": 10, "excess_total_return": 0.2479},
                "20": {"experiment_id": "lightgbm15_h20", "horizon": 20, "excess_total_return": -0.1831},
            },
        })
        with patch.object(paper, "PROJECT_ROOT", directory):
            self.assertEqual(paper._selected_horizon(), 10)

    def test_missing_summary_falls_back_to_ten(self):
        directory = self._summary({})
        with patch.object(paper, "PROJECT_ROOT", directory):
            self.assertEqual(paper._selected_horizon(), 10)

    def test_null_excess_is_skipped_not_compared(self):
        directory = self._summary({
            "selected_by_horizon": {
                "5": {"horizon": 5, "excess_total_return": None},
                "10": {"horizon": 10, "excess_total_return": -0.5},
            },
        })
        with patch.object(paper, "PROJECT_ROOT", directory):
            self.assertEqual(paper._selected_horizon(), 10)


class RebalanceCadenceTests(unittest.TestCase):
    def test_first_entry_always_passes(self):
        # An empty ledger has no phase yet, so it must accept its first order.
        self.assertTrue(paper.rebalance_due(pd.Timestamp("2026-10-26"), 10, None))

    def test_rerunning_the_same_date_is_not_a_new_rebalance(self):
        # Settling a date and re-recording it refreshes direction; it must not
        # be treated as an extra rebalance or the cadence silently shortens.
        anchor = pd.Timestamp("2026-10-20")
        self.assertTrue(paper.rebalance_due(anchor, 10, anchor))

    def test_date_before_the_last_rebalance_is_refused(self):
        self.assertFalse(paper.rebalance_due(pd.Timestamp("2026-10-19"), 20, pd.Timestamp("2026-10-20")))

    def test_off_schedule_date_is_refused(self):
        # 2026-10-20 was a recorded rebalance; 2026-10-27 is only five sessions
        # later, so booking it would halve the rebalance interval.
        self.assertFalse(paper.rebalance_due(pd.Timestamp("2026-10-27"), 10, pd.Timestamp("2026-10-20")))

    def test_horizon_sessions_later_passes(self):
        # Ten trading sessions after 2026-10-20 is 2026-11-03.
        self.assertTrue(paper.rebalance_due(pd.Timestamp("2026-11-03"), 10, pd.Timestamp("2026-10-20")))


class PendingFillUpgradeTests(unittest.TestCase):
    """A fill written before its quote existed must be completable later.

    ``paper-settle`` runs on the signal session, when the execution session has
    no quotes yet: every row lands as 等待入场日行情. If those rows could never
    be replaced, re-running settle once the quotes arrive would append nothing,
    every order would stay pending forever, and the execution-cost estimate
    would never collect a single observation.
    """

    def _fill(self, status, value):
        return pd.DataFrame([{"order_id": "a", "symbol": "000001", "side": "buy",
                              "open_vs_vwap_bps": value, "status": status}])

    def test_pending_row_is_completed_by_a_later_settle(self):
        path = paper.LEDGER / "_test_upgrade.csv"
        paper.LEDGER.mkdir(parents=True, exist_ok=True)
        paper._append_unique(path, self._fill("等待入场日行情", np.nan), ["order_id"])
        try:
            out = paper._append_unique(path, self._fill("已回填", 12.5), ["order_id"],
                                       upgrade_pending=True)
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["status"], "已回填")
        self.assertAlmostEqual(float(out.iloc[0]["open_vs_vwap_bps"]), 12.5)

    def test_a_settled_measurement_is_never_rewritten(self):
        # A later data revision must not silently change a recorded observation.
        path = paper.LEDGER / "_test_upgrade2.csv"
        paper.LEDGER.mkdir(parents=True, exist_ok=True)
        paper._append_unique(path, self._fill("已回填", 12.5), ["order_id"])
        try:
            out = paper._append_unique(path, self._fill("已回填", 99.0), ["order_id"],
                                       upgrade_pending=True)
        finally:
            path.unlink(missing_ok=True)
        self.assertAlmostEqual(float(out.iloc[0]["open_vs_vwap_bps"]), 12.5)

    def test_other_orders_are_untouched_while_one_upgrades(self):
        path = paper.LEDGER / "_test_upgrade3.csv"
        paper.LEDGER.mkdir(parents=True, exist_ok=True)
        stored = pd.DataFrame([
            {"order_id": "a", "symbol": "000001", "side": "buy", "open_vs_vwap_bps": np.nan, "status": "等待入场日行情"},
            {"order_id": "b", "symbol": "000002", "side": "buy", "open_vs_vwap_bps": np.nan, "status": "等待入场日行情"},
        ])
        paper._append_unique(path, stored, ["order_id"])
        try:
            out = paper._append_unique(path, self._fill("已回填", 7.0), ["order_id"],
                                       upgrade_pending=True)
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(len(out), 2)
        row = out.set_index("order_id")
        self.assertEqual(row.loc["a", "status"], "已回填")
        self.assertEqual(row.loc["b", "status"], "等待入场日行情")

    def test_orders_do_not_get_the_upgrade_behaviour(self):
        # An order is a commitment, not a measurement: recording the same id
        # again must not overwrite it unless the caller asked for that.
        path = paper.LEDGER / "_test_upgrade4.csv"
        paper.LEDGER.mkdir(parents=True, exist_ok=True)
        first = pd.DataFrame([{"order_id": "a", "status": "已回填", "v": 1.0}])
        paper._append_unique(path, first, ["order_id"])
        try:
            out = paper._append_unique(path, pd.DataFrame([{"order_id": "a", "status": "已回填", "v": 2.0}]),
                                       ["order_id"])
        finally:
            path.unlink(missing_ok=True)
        self.assertAlmostEqual(float(out.iloc[0]["v"]), 1.0)


class OrderReplaceTests(unittest.TestCase):
    def test_same_signal_date_replaces_the_earlier_plan(self):
        # Direction depends on the position book, so re-recording one signal date
        # after a settlement must overwrite that date instead of being ignored.
        path = paper.LEDGER / "_test_orders.csv"
        paper.LEDGER.mkdir(parents=True, exist_ok=True)
        first = pd.DataFrame([{"order_id": "a", "signal_date": "2026-01-05", "symbol": "000001",
                               "action": "open", "side": "buy"}])
        paper._append_unique(path, first, ["order_id"])
        second = pd.DataFrame([{"order_id": "a", "signal_date": "2026-01-05", "symbol": "000001",
                                "action": "add", "side": "buy"}])
        try:
            merged = paper._append_unique(path, second, ["order_id"],
                                          replace_where=("signal_date", "2026-01-05"))
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged.iloc[0]["action"], "add")

    def test_other_signal_dates_are_preserved(self):
        path = paper.LEDGER / "_test_orders2.csv"
        paper.LEDGER.mkdir(parents=True, exist_ok=True)
        old = pd.DataFrame([{"order_id": "a", "signal_date": "2026-01-04", "symbol": "000001",
                             "action": "open", "side": "buy"}])
        paper._append_unique(path, old, ["order_id"])
        new = pd.DataFrame([{"order_id": "b", "signal_date": "2026-01-05", "symbol": "000002",
                             "action": "open", "side": "buy"}])
        try:
            merged = paper._append_unique(path, new, ["order_id"],
                                          replace_where=("signal_date", "2026-01-05"))
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(len(merged), 2)


class AtomicWriteTests(unittest.TestCase):
    """An interrupted write must not be able to truncate the ledger.

    The ledger is append-only evidence and cannot be reconstructed: it is the
    only record of what the strategy committed to on a given signal date. The
    original implementation called ``frame.to_csv(path)``, which truncates
    before writing, so a crash or a full disk between those two moments would
    have destroyed it. These tests pin the ordering that makes that impossible.
    """

    def test_the_old_ledger_survives_a_write_that_dies_midway(self):
        """The failure mode is truncate-then-die, not refuse-to-start.

        ``to_csv`` opens the target with mode "w", so a crash after that point
        leaves zero or half a file. The fake here reproduces that exactly —
        truncate whatever path it is handed, then raise — because a mock that
        simply raises would leave the original untouched and pass even against
        the non-atomic implementation, testing nothing.
        """

        def truncate_then_die(self, path_or_buf, *args, **kwargs):
            Path(path_or_buf).write_text("", encoding="utf-8")
            raise OSError("磁盘满")

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fills.csv"
            paper._append_unique(path, pd.DataFrame([{"order_id": "a"}]), ["order_id"])
            before = path.read_bytes()
            with patch.object(paper.pd.DataFrame, "to_csv", truncate_then_die):
                with self.assertRaises(OSError):
                    paper._append_unique(path, pd.DataFrame([{"order_id": "b"}]), ["order_id"])
            self.assertEqual(path.read_bytes(), before, "写入失败不得损坏已有台账")

    def test_no_temporary_file_is_left_behind(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fills.csv"
            paper._append_unique(path, pd.DataFrame([{"order_id": "a"}]), ["order_id"])
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["fills.csv"])

    def test_an_atomic_write_leaves_the_complete_merged_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fills.csv"
            paper._append_unique(path, pd.DataFrame([{"order_id": "a"}]), ["order_id"])
            paper._append_unique(path, pd.DataFrame([{"order_id": "b"}]), ["order_id"])
            stored = pd.read_csv(path)
            self.assertEqual(list(stored["order_id"]), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
