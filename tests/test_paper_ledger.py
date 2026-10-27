from __future__ import annotations

import unittest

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


if __name__ == "__main__":
    unittest.main()
