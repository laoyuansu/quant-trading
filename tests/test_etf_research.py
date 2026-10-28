"""The fund track must not inherit the cross-section's assumptions.

Two failures are worth pinning above all others. The first is silent and total:
reusing the stock label construction on a single instrument demeans each day's
return by itself, so every target is exactly zero and the model trains on
nothing — with no error, no warning, and a full-looking artifact directory. The
second is a budget leak: a shared ledger or shared output directory would let a
fund run consume units reserved for the twelve frozen stock experiments.
"""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quant_stock.etf_research import (
    ETF_COST_BPS, ETF_EXPERIMENT_LIMIT, GATE, build_ts_labels, plan_experiments,
    time_series_ic,
)
from quant_stock.features import build_labels, market_calendar


def _panel(sessions: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=sessions)
    steps = rng.normal(0.0004, 0.015, sessions)
    close = 1.0 * np.cumprod(1 + steps)
    opening = close * (1 + rng.normal(0, 0.002, sessions))
    frame = pd.DataFrame({
        "symbol": "513770", "date": dates,
        "open": opening, "high": np.maximum(opening, close) * 1.004,
        "low": np.minimum(opening, close) * 0.996, "close": close,
        "volume": rng.integers(1_000_000, 9_000_000, sessions).astype(float),
        "tradestatus": 1, "is_st": 0,
        "raw_open": opening, "raw_close": close, "raw_preclose": np.r_[opening[0], close[:-1]],
    })
    frame.attrs["market_calendar"] = pd.DatetimeIndex(dates)
    return frame


class DemeaningTrapTests(unittest.TestCase):
    """The defect that makes the stock label unusable for one instrument."""

    def test_the_stock_label_collapses_to_zero_on_a_single_instrument(self):
        panel = _panel()
        labels = build_labels(panel, 5)
        non_null = labels["target"].dropna()
        self.assertGreater(len(non_null), 100, "样本太少，测不出这个问题")
        self.assertEqual(float(non_null.abs().max()), 0.0,
                         "单标的时横截面去均值必然把 target 压成 0；若不为 0，说明假设已变")

    def test_the_time_series_label_keeps_the_actual_return(self):
        panel = _panel()
        labels = build_ts_labels(panel, 5)
        non_null = labels["target"].dropna()
        self.assertGreater(len(non_null), 100)
        self.assertGreater(float(non_null.abs().max()), 0.01)
        self.assertGreater(non_null.nunique(), 100)

    def test_the_two_labels_agree_on_the_underlying_return(self):
        """Only the demeaning differs; the forward return itself must be identical."""
        panel = _panel()
        stock = build_labels(panel, 5).set_index("date")["next_return"]
        fund = build_ts_labels(panel, 5).set_index("date")["next_return"]
        joined = pd.concat([stock, fund], axis=1, keys=["stock", "fund"]).dropna()
        self.assertGreater(len(joined), 100)
        np.testing.assert_allclose(joined["stock"].to_numpy(), joined["fund"].to_numpy())

    def test_labels_respect_the_horizon_on_the_session_grid(self):
        panel = _panel()
        short = build_ts_labels(panel, 5).set_index("date")["target"]
        long = build_ts_labels(panel, 10).set_index("date")["target"]
        # The 5-day label must exist on sessions where the 10-day one does not.
        self.assertGreater(int(short.notna().sum()), int(long.notna().sum()))


class BudgetIsolationTests(unittest.TestCase):
    """A fund experiment must never spend a stock budget unit."""

    def test_the_fund_ledger_is_not_the_stock_ledger(self):
        from quant_stock import etf_research
        from quant_stock.research import OUTPUT as STOCK_OUTPUT
        self.assertNotEqual(Path(etf_research.OUTPUT).resolve(), Path(STOCK_OUTPUT).resolve())
        self.assertIn("etf", str(etf_research.LEDGER))
        self.assertNotIn("research", str(etf_research.LEDGER))

    def test_the_fund_budget_is_separate_and_smaller(self):
        from quant_stock.research import EXPERIMENT_LIMIT
        self.assertNotEqual(ETF_EXPERIMENT_LIMIT, EXPERIMENT_LIMIT)
        self.assertLessEqual(ETF_EXPERIMENT_LIMIT, EXPERIMENT_LIMIT)

    def test_the_plan_fits_within_the_fund_budget(self):
        """A plan larger than its own cap would refuse itself on every run."""
        self.assertLessEqual(len(plan_experiments()), ETF_EXPERIMENT_LIMIT)

    def test_fund_costs_are_cheaper_than_stock_costs(self):
        """An ETF pays no stamp duty and no transfer fee; pretending otherwise
        would make the track look worse than it is, but a flattering number
        would be worse still."""
        self.assertGreater(ETF_COST_BPS, 0)
        self.assertLess(ETF_COST_BPS, 10.2)


class GateTests(unittest.TestCase):
    """Thresholds are fixed before training; moving one after seeing a result
    turns a test into a rationalisation."""

    def test_the_gate_names_every_criterion_it_scores(self):
        for key in ("excess_total_return", "rank_ic", "strategy_sharpe_no_risk_free",
                    "positive_quarters", "fold_count"):
            self.assertIn(key, GATE)

    def test_a_negative_sharpe_cannot_pass_however_good_the_excess(self):
        """The real 513770 result: +16.3% excess on a -0.039 Sharpe.

        That profile is "lost less than buy-and-hold", not "made money". The
        gate must reject it, and this pins that judgement against a future
        relaxation.
        """
        from quant_stock.etf_research import _gate
        row = {"excess_total_return": 0.163, "rank_ic": 0.0457,
               "strategy_sharpe_no_risk_free": -0.039,
               "strategy_max_drawdown_net": -0.281, "stress_excess_total_return": 0.143,
               "positive_quarters": 0.6, "fold_count": 15}
        verdict = _gate(row, pd.DataFrame())
        self.assertEqual(verdict["status"], "failed")
        self.assertIn("扣费夏普未为正", verdict["reasons"])

    def test_too_few_folds_fails_rather_than_passing_quietly(self):
        from quant_stock.etf_research import _gate
        row = {"excess_total_return": 0.5, "rank_ic": 0.2,
               "strategy_sharpe_no_risk_free": 1.5, "strategy_max_drawdown_net": -0.1,
               "stress_excess_total_return": 0.4, "positive_quarters": 0.9, "fold_count": 3}
        self.assertEqual(_gate(row, pd.DataFrame())["status"], "failed")


class SignalMetricTests(unittest.TestCase):
    def test_a_constant_score_yields_no_correlation(self):
        frame = pd.DataFrame({"score": [1.0] * 20, "next_return": np.linspace(-.1, .1, 20)})
        self.assertTrue(np.isnan(time_series_ic(frame)))

    def test_a_perfect_ordering_is_detected(self):
        frame = pd.DataFrame({"score": np.arange(30.0),
                              "next_return": np.arange(30.0) + np.random.default_rng(0).normal(0, .1, 30)})
        self.assertGreater(time_series_ic(frame), 0.9)

    def test_a_reversed_ordering_is_negative(self):
        frame = pd.DataFrame({"score": np.arange(30.0),
                              "next_return": -np.arange(30.0) + np.random.default_rng(0).normal(0, .1, 30)})
        self.assertLess(time_series_ic(frame), -0.9)


if __name__ == "__main__":
    unittest.main()
