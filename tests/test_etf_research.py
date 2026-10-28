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


class CompoundedExcessTests(unittest.TestCase):
    """Compounding quarterly *differences* is not a return, and the difference
    is not small enough to ignore.

    This is pinned with the shape that exposed it: a strategy that sits flat
    while its benchmark gains 29.7% in a single quarter. The account finished
    22.9% behind the benchmark's end value; an earlier implementation reported
    -29.7%, and compounding that error across sixteen quarters flipped the sign
    of 44 of 366 stored artifacts.
    """

    def _quarters(self, strategy, benchmark):
        return pd.DataFrame({"strategy": strategy, "benchmark": benchmark,
                             "excess": np.array(strategy) - np.array(benchmark)})

    def test_a_flat_strategy_against_a_rising_benchmark(self):
        from quant_stock.etf_research import compounded_excess
        quarters = self._quarters([0.0] * 3 + [0.0], [0.10, -0.05, 0.297, -0.02])
        expected = 1.0 / (1.10 * 0.95 * 1.297 * 0.98) - 1
        self.assertAlmostEqual(compounded_excess(quarters), expected, places=12)
        # The old definition is not merely imprecise, it has the wrong magnitude.
        legacy = float(np.prod(1 + quarters["excess"]) - 1)
        self.assertLess(legacy, expected)
        self.assertGreater(abs(legacy - expected), 0.02)

    def test_it_telescopes_to_the_ratio_of_totals(self):
        """Two independent routes to the same number must agree."""
        from quant_stock.etf_research import compounded_excess
        rng = np.random.default_rng(3)
        strategy = rng.normal(0.01, 0.08, 16)
        benchmark = rng.normal(0.004, 0.07, 16)
        quarters = self._quarters(list(strategy), list(benchmark))
        by_quarters = compounded_excess(quarters)
        by_totals = ((1 + strategy).prod() / (1 + benchmark).prod() - 1)
        self.assertAlmostEqual(by_quarters, by_totals, places=12)

    def test_an_empty_table_yields_nothing_rather_than_zero(self):
        from quant_stock.etf_research import compounded_excess
        self.assertIsNone(compounded_excess(pd.DataFrame()))

    def test_it_never_turns_a_positive_excess_negative(self):
        """The bug was one-sided: compounding a difference always drifts down.

        A strategy that beats its benchmark in every quarter must come out
        positive, whatever the benchmark's own growth.
        """
        from quant_stock.etf_research import compounded_excess
        quarters = self._quarters([0.05] * 8, [0.30, -0.25, 0.40, -0.30, 0.20, -0.15, 0.35, -0.20])
        self.assertGreater(compounded_excess(quarters), 0)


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


class StoppingRuleTests(unittest.TestCase):
    """The stopping rule is only worth writing down if it can say no.

    These pin the arithmetic of ``scripts/etf_pool_study.py::judge`` against the
    exact shapes it must classify, including the one that matters most: a pool
    that looks wide but is really two correlated trades has to come back as
    "no verdict" rather than as either success or failure.
    """

    def _table(self, pairs):
        import pandas as pd
        return pd.DataFrame([{"symbol": s, "experiment_id": f"e{i}",
                              "strategy_sharpe_no_risk_free": sh,
                              "compounded_excess": ex, "fold_count": 15, "rank_ic": 0.02}
                             for i, (s, sh, ex) in enumerate(pairs)])

    _UNSET = object()

    def _judge(self, table, effective, passers=_UNSET):
        import importlib.util
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / "scripts" / "etf_pool_study.py"
        spec = importlib.util.spec_from_file_location("etf_pool_study", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # ``passers`` defaults to the pool's own width so the older tests read
        # as "clusters are not the obstacle here". An explicit None must stay
        # None — that is the fail-safe path under test.
        if passers is self._UNSET:
            passers = {"instruments": 8, "effective": effective}
        return module.judge(table, {"instruments": 56, "effective": effective}, passers)

    def test_too_few_clusters_is_no_verdict_not_failure(self):
        """A wide pool of near-duplicates has not tested the hypothesis."""
        table = self._table([(f"s{i}", 0.5, 0.2) for i in range(20)])
        verdict = self._judge(table, effective=1.6)
        self.assertEqual(verdict["verdict"], "C_no_verdict")
        self.assertIn("有效独立簇", verdict["reason"])

    def test_all_negative_is_a_failure(self):
        table = self._table([(f"s{i}", -0.3, -0.1) for i in range(30)])
        self.assertEqual(self._judge(table, effective=8)["verdict"], "B_failed")

    def test_a_handful_of_winners_in_a_large_pool_is_not_success(self):
        """Three of thirty is 10% only by accident of the denominator."""
        table = self._table([(f"s{i}", -0.2, -0.1) for i in range(27)]
                            + [(f"w{i}", 0.4, 0.05) for i in range(3)])
        verdict = self._judge(table, effective=8)
        self.assertEqual(verdict["verdict"], "B_failed")

    def test_exactly_ten_percent_does_not_pass(self):
        """3 of 30 is exactly 10.0%; a ≥ test would pass on the nose.

        The boundary is not a real distinction at this denominator, so the rule
        requires a clear margin. This is the case that forced the rule to say
        "strictly greater" rather than "at least".
        """
        table = self._table([(f"s{i}", -0.2, -0.1) for i in range(27)]
                            + [(f"w{i}", 0.4, 0.05) for i in range(3)])
        self.assertEqual(self._judge(table, effective=8)["verdict"], "B_failed")

    def test_a_clear_margin_with_enough_clusters_is_success(self):
        """2 of 20 is 10.0% too, so use 3 of 20 (15%) for the passing case."""
        table = self._table([(f"s{i}", -0.2, -0.1) for i in range(17)]
                            + [(f"w{i}", 0.4, 0.05) for i in range(3)])
        self.assertEqual(self._judge(table, effective=8)["verdict"], "A_success")

    def test_positive_sharpe_alone_never_passes(self):
        """The 588000 lesson: Sharpe 0.229 with -14.4% compounded excess.

        The figure was -58.4% before the excess definition was corrected; the
        lesson survives the correction with a smaller but still decisive gap.
        """
        table = self._table([(f"s{i}", 0.3, -0.5) for i in range(30)])
        verdict = self._judge(table, effective=8)
        self.assertEqual(verdict["verdict"], "B_failed")
        self.assertEqual(verdict["count_both_positive"], 0)

    def test_narrow_passers_do_not_count_as_success(self):
        """The first real pool run: 11.9% passed, but only 2.31 clusters wide.

        Condition A was written with two halves and the code only implemented
        the first. Forty passers spread over twenty-two funds still resolved to
        2.3 independent directions — a pool that hands back several views of one
        or two trades has not tested the hypothesis, so it cannot be success.
        """
        table = self._table([(f"s{i}", -0.2, -0.1) for i in range(25)]
                            + [(f"w{i}", 0.4, 0.05) for i in range(5)])
        verdict = self._judge(table, effective=8, passers={"effective": 2.31})
        self.assertEqual(verdict["verdict"], "C_no_verdict")
        self.assertIn("有效独立簇", verdict["reason"])
        self.assertIn("2.31", verdict["reason"])

    def test_wide_passers_are_still_success(self):
        """The same share with genuinely independent passers must still pass."""
        table = self._table([(f"s{i}", -0.2, -0.1) for i in range(25)]
                            + [(f"w{i}", 0.4, 0.05) for i in range(5)])
        verdict = self._judge(table, effective=8, passers={"effective": 4.2})
        self.assertEqual(verdict["verdict"], "A_success")

    def test_a_missing_passer_count_never_grants_success(self):
        """Fail safe: an uncomputed half must not read as a satisfied half."""
        table = self._table([(f"s{i}", -0.2, -0.1) for i in range(25)]
                            + [(f"w{i}", 0.4, 0.05) for i in range(5)])
        verdict = self._judge(table, effective=8, passers=None)
        self.assertEqual(verdict["verdict"], "C_no_verdict")
        self.assertIn("无法核实", verdict["reason"])

    def test_the_derived_excess_wins_over_the_stored_one(self):
        """A table carrying both columns must be judged on the derived one.

        The stored ``compounded_excess`` was computed by compounding quarterly
        *differences*, which is not a return. ``collect`` now derives
        ``excess_geometric`` from the two total-return columns, which were never
        wrong. If both are present and the stored one wins, every re-run of the
        pool study silently reuses a figure computed by a definition that has
        since been corrected. This table is the shape that exposed it: same
        Sharpe, opposite sign on the two columns — the verdict has to follow
        ``excess_geometric``.
        """
        table = self._table([(f"s{i}", -0.2, -0.5) for i in range(17)]
                            + [(f"w{i}", 0.4, -0.5) for i in range(3)])
        table["excess_geometric"] = [-0.5] * 17 + [0.05] * 3
        verdict = self._judge(table, effective=8)
        self.assertEqual(verdict["count_both_positive"], 3)
        self.assertEqual(verdict["verdict"], "A_success")

    def test_without_the_derived_column_it_falls_back_to_the_stored_one(self):
        """Old tests and stored tables carry only ``compounded_excess``."""
        table = self._table([(f"s{i}", -0.2, -0.1) for i in range(30)])
        self.assertNotIn("excess_geometric", table.columns)
        self.assertEqual(self._judge(table, effective=8)["verdict"], "B_failed")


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
