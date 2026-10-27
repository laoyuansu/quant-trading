from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quant_stock.model import (
    FEATURES, build_dataset, build_features, fit_model, predict_scores,
    walk_forward_predictions, signal_diagnostics, simulate_portfolio,
)
from quant_stock.features import build_labels
from quant_stock.execution import performance_metrics, _limit_pct


def price_panel(sessions=200, symbols=("000001", "000002", "600000", "600036", "600519")):
    dates = pd.bdate_range("2018-01-01", periods=sessions)
    pieces = []
    for i, symbol in enumerate(symbols):
        price = 10 + i + np.arange(sessions) * 0.01 + np.sin(np.arange(sessions) / (5 + i)) * 0.1
        pieces.append(pd.DataFrame({
            "date": dates, "symbol": symbol, "open": price, "close": price * 1.002,
            "high": price * 1.01, "low": price * 0.99, "volume": 100000 + np.arange(sessions) * 31,
            "raw_open": price, "raw_close": price * 1.002,
            "raw_high": price * 1.01, "raw_low": price * 0.99,
            "raw_preclose": np.r_[price[0] * 1.002, price[:-1] * 1.002],
            "tradestatus": 1, "is_st": 0,
        }))
    return pd.concat(pieces, ignore_index=True)


class FeatureAndLabelTests(unittest.TestCase):
    def test_latest_feature_does_not_require_future_label(self):
        panel = price_panel()
        features = build_features(panel)
        dataset = build_dataset(panel, horizon=20)
        latest = panel["date"].max()
        self.assertEqual(features["date"].max(), latest)
        self.assertTrue(dataset.loc[dataset["date"] == latest, "target"].isna().all())
        self.assertEqual(dataset["date"].max(), latest)

    def test_label_is_next_open_to_exact_horizon_open(self):
        panel = price_panel(100, ("000001",))
        labels = build_labels(panel, 5)
        expected = panel.iloc[16]["open"] / panel.iloc[11]["open"] - 1
        row = labels.iloc[10]
        self.assertAlmostEqual(row["next_return"], expected)
        self.assertEqual(row["label_start_date"], panel.iloc[11]["date"])
        self.assertEqual(row["label_end_date"], panel.iloc[16]["date"])

    def test_missing_session_does_not_shift_entry_to_later_bar(self):
        panel = price_panel(100, ("000001", "000002"))
        missing = panel["date"].unique()[11]
        panel = panel.loc[~((panel["symbol"] == "000001") & (panel["date"] == missing))]
        labels = build_labels(panel, 5)
        before = pd.bdate_range("2018-01-01", periods=100)[10]
        self.assertTrue(labels.loc[(labels["symbol"] == "000001") & (labels["date"] == before), "next_return"].isna().all())

    def test_future_prices_do_not_change_past_features(self):
        panel = price_panel()
        cutoff = panel["date"].unique()[120]
        original = build_features(panel)
        changed = panel.copy()
        changed.loc[changed["date"] > cutoff, ["close", "open", "high", "low"]] *= 3
        altered = build_features(changed)
        pd.testing.assert_frame_equal(original.loc[original["date"] <= cutoff, FEATURES], altered.loc[altered["date"] <= cutoff, FEATURES])

    def test_suspended_entry_is_not_a_label(self):
        panel = price_panel(100, ("000001",))
        panel.loc[11, "tradestatus"] = 0
        self.assertTrue(pd.isna(build_labels(panel, 5).iloc[10]["next_return"]))

    def test_official_calendar_preserves_session_missing_for_every_stock(self):
        panel = price_panel(100)
        calendar = pd.DatetimeIndex(sorted(panel.date.unique()))
        panel = panel.loc[panel.date != calendar[11]].copy()
        panel.attrs["market_calendar"] = calendar
        labels = build_labels(panel, 5)
        rows = labels.loc[labels.date == calendar[10]]
        self.assertTrue(rows.next_return.isna().all())
        self.assertTrue(rows.label_start_date.eq(calendar[11]).all())


class ModelTests(unittest.TestCase):
    def test_training_label_must_not_cross_validation(self):
        data = build_dataset(price_panel(300), 5).dropna(subset=["target"])
        dates = sorted(data["date"].unique())
        train = data.loc[data["date"] < dates[130]]
        valid = data.loc[data["date"] >= dates[130]]
        with self.assertRaisesRegex(ValueError, "标签跨越"):
            fit_model(train, valid, "ridge", horizon=5)

    def test_ridge_scaler_uses_training_only_and_latest_predicts(self):
        panel = price_panel(300)
        data = build_dataset(panel, 5)
        dates = sorted(data["date"].unique())
        valid_start = dates[150]
        train = data.loc[data["label_end_date"] < valid_start]
        valid = data.loc[(data["date"] >= valid_start) & data["target"].notna()]
        model = fit_model(train, valid, "ridge", horizon=5)
        np.testing.assert_allclose(model.estimator.named_steps["standardscaler"].mean_, train[FEATURES].mean())
        features = build_features(panel)
        latest = features.loc[features["date"] == features["date"].max()]
        predicted = predict_scores(model, latest)
        self.assertEqual(len(predicted), 5)
        self.assertTrue(predicted["score"].notna().all())

    def test_walk_forward_purges_by_label_end_and_date_groups(self):
        panel = price_panel(800)
        result = walk_forward_predictions(panel, 20, "momentum", evaluation_start="2019-06-01", train_sessions=200, valid_sessions=60, min_train_sessions=80)
        self.assertGreaterEqual(len(result.folds), 4)
        self.assertTrue((result.folds["train_label_max"] < result.folds["valid_start"]).all())
        self.assertTrue((result.folds["valid_label_max"] < result.folds["eval_start"]).all())
        self.assertTrue(result.predictions.groupby("date")["fold"].nunique().eq(1).all())
        self.assertEqual(result.predictions["date"].max(), panel["date"].max())
        diagnostics = signal_diagnostics(result.predictions)
        self.assertEqual(len(diagnostics["quantile_returns"]), 5)

    def test_lightgbm_uses_validation_early_stop_and_explicit_bagging(self):
        panel = price_panel(300)
        data = build_dataset(panel, 5)
        dates = sorted(data.date.unique())
        valid_start = dates[150]
        train = data.loc[data.label_end_date < valid_start]
        valid = data.loc[(data.date >= valid_start) & data.target.notna()]
        fitted = fit_model(train, valid, "lightgbm", {"n_estimators": 30, "early_stopping_rounds": 5}, 5)
        self.assertGreater(fitted.best_iteration, 0)
        self.assertLessEqual(fitted.best_iteration, 30)
        self.assertEqual(fitted.estimator.get_params()["subsample_freq"], 1)
        latest = build_features(panel).tail(5)
        self.assertTrue(predict_scores(fitted, latest).score.notna().all())


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.panel = price_panel(8, ("000001", "000002"))
        self.dates = sorted(self.panel["date"].unique())

    def signals(self, last=4):
        return pd.DataFrame([{"date": day, "symbol": symbol, "score": score, "horizon": 5} for day in self.dates[:last] for symbol, score in (("000001", 1.0), ("000002", 0.0))])

    def test_orders_execute_after_signal_and_cash_nonnegative(self):
        result = simulate_portfolio(self.panel, self.signals(), top_k=1, max_weight=1, rebalance_every=1, cost_bps=10, slippage_bps=5)
        filled = result.trades.loc[result.trades["status"] == "filled"]
        self.assertTrue((filled["date"] > filled["signal_date"]).all())
        self.assertEqual(filled.iloc[0]["date"], self.dates[1])
        self.assertTrue(result.daily_returns["cash"].ge(-1e-7).all())
        self.assertGreater(result.daily_returns["trading_cost"].sum(), 0)

    def test_same_portfolio_gets_same_costed_baseline(self):
        signals = self.signals()
        signals["score"] = 1.0
        result = simulate_portfolio(self.panel, signals, top_fraction=1, max_weight=1, rebalance_every=1)
        np.testing.assert_allclose(result.daily_returns["net_return"], result.daily_returns["benchmark_net_return"])

    def test_nonpositive_scores_do_not_create_strategy_orders(self):
        signals = self.signals()
        signals["score"] = -0.2
        result = simulate_portfolio(self.panel, signals, top_k=1, max_weight=1)
        self.assertEqual(len(result.trades), 0)
        self.assertTrue(result.daily_returns.holdings.eq(0).all())
        self.assertGreater(result.daily_returns.benchmark_turnover.sum(), 0)

    def test_risk_warning_blocks_new_buy(self):
        panel = self.panel.copy()
        panel.loc[panel.symbol == "000001", "is_st"] = 1
        result = simulate_portfolio(panel, self.signals(), top_k=1, max_weight=1)
        self.assertIn("risk_warning", set(result.trades.reason))
        self.assertTrue(result.daily_returns.holdings.eq(0).all())

    def test_existing_risk_warning_share_can_be_sold(self):
        panel = self.panel.copy()
        panel.loc[(panel.symbol == "000001") & (panel.date >= self.dates[2]), "is_st"] = 1
        signals = self.signals()
        signals.loc[(signals.date >= self.dates[1]) & (signals.symbol == "000002"), "score"] = 2
        result = simulate_portfolio(panel, signals, top_k=1, max_weight=1, rebalance_every=1)
        sells = result.trades.loc[(result.trades.symbol == "000001") & (result.trades.side == "sell") & (result.trades.date == self.dates[2])]
        self.assertIn("filled", set(sells.status))

    def test_mainboard_risk_warning_limit_changes_on_2026_07_06(self):
        for symbol in ("000001", "600000"):
            self.assertEqual(_limit_pct(symbol, pd.Timestamp("2026-07-03"), True), .05)
            self.assertEqual(_limit_pct(symbol, pd.Timestamp("2026-07-06"), True), .10)
        self.assertEqual(_limit_pct("300001", pd.Timestamp("2026-07-06"), True), .20)

    def test_open_orders_do_not_use_todays_closing_prices(self):
        original = simulate_portfolio(self.panel, self.signals(), top_k=1, max_weight=1, rebalance_every=1)
        changed = self.panel.copy()
        changed.loc[changed["date"] >= self.dates[2], "close"] *= 3
        changed.loc[changed["date"] >= self.dates[2], "raw_close"] *= 2
        altered = simulate_portfolio(changed, self.signals(), top_k=1, max_weight=1, rebalance_every=1)
        cols = ["symbol", "side", "status", "quantity", "price", "commission", "slippage"]
        pd.testing.assert_frame_equal(original.trades.loc[original.trades["date"] == self.dates[2], cols].reset_index(drop=True), altered.trades.loc[altered.trades["date"] == self.dates[2], cols].reset_index(drop=True))

    def test_limit_up_blocks_buy(self):
        panel = self.panel.copy()
        row = (panel["symbol"] == "000001") & (panel["date"] == self.dates[1])
        panel.loc[row, "raw_open"] = panel.loc[row, "raw_preclose"] * 1.1
        result = simulate_portfolio(panel, self.signals(1), top_k=1, max_weight=1)
        self.assertIn("limit_up", set(result.trades["reason"]))
        self.assertEqual(result.daily_returns.iloc[0]["holdings"], 0)

    def test_suspension_does_not_erase_owned_stock(self):
        panel = self.panel.copy()
        suspended = (panel["symbol"] == "000001") & (panel["date"] == self.dates[2])
        panel.loc[suspended, "tradestatus"] = 0
        signals = self.signals(3)
        signals.loc[(signals["date"] >= self.dates[1]) & (signals["symbol"] == "000002"), "score"] = 2
        result = simulate_portfolio(panel, signals, top_k=1, max_weight=1, rebalance_every=1)
        blocked = result.trades.loc[(result.trades["date"] == self.dates[2]) & (result.trades["side"] == "sell")]
        self.assertIn("suspended", set(blocked["reason"]))
        self.assertGreaterEqual(result.daily_returns.loc[result.daily_returns["date"] == self.dates[2], "holdings"].iloc[0], 1)

    def test_missing_held_bar_keeps_stale_value_and_flags_it(self):
        panel = self.panel.loc[~((self.panel["symbol"] == "000001") & (self.panel["date"] == self.dates[2]))]
        result = simulate_portfolio(panel, self.signals(), top_k=1, max_weight=1, rebalance_every=1)
        self.assertGreater(result.metrics["stale_valuation_count"], 0)
        self.assertGreater(result.daily_returns.loc[result.daily_returns["date"] == self.dates[2], "holdings"].iloc[0], 0)

    def test_first_day_loss_is_counted_in_drawdown(self):
        metrics = performance_metrics(pd.DataFrame({"net_return": [-0.1, 0.0], "benchmark_net_return": [0, 0], "turnover": [0, 0], "trading_cost": [0, 0]}))
        self.assertAlmostEqual(metrics["strategy_max_drawdown_net"], -0.1)

    def test_old_data_cannot_claim_executable_prices(self):
        panel = self.panel.drop(columns=["raw_open"])
        result = simulate_portfolio(panel, self.signals(1), top_k=1, max_weight=1)
        self.assertFalse(result.metrics["execution_data_complete"])
        self.assertIn("raw_price_missing", set(result.trades["reason"]))

    def test_whole_market_missing_bar_is_still_a_valuation_session(self):
        panel = self.panel.loc[self.panel.date != self.dates[2]].copy()
        panel.attrs["market_calendar"] = pd.DatetimeIndex(self.dates)
        result = simulate_portfolio(panel, self.signals(), top_k=1, max_weight=1, rebalance_every=1)
        row = result.daily_returns.loc[result.daily_returns.date == self.dates[2]].iloc[0]
        self.assertGreater(row.stale_positions, 0)
        self.assertGreater(row.holdings, 0)

    def test_short_suspension_is_pending_not_a_valuation_defect(self):
        panel = self.panel.loc[~((self.panel["symbol"] == "000001") & (self.panel["date"] == self.dates[2]))]
        result = simulate_portfolio(panel, self.signals(), top_k=1, max_weight=1, rebalance_every=1,
                                    delisting_grace_sessions=10)
        self.assertEqual(result.metrics["unsettled_valuation_count"], 0)
        self.assertEqual(result.metrics["pending_settlement_positions"], 0)
        self.assertGreater(result.metrics["stale_valuation_count"], 0)

    def test_quote_gap_beyond_grace_settles_to_cash(self):
        panel = self.panel.loc[~((self.panel["symbol"] == "000001") & (self.panel["date"] >= self.dates[3]))].copy()
        result = simulate_portfolio(panel, self.signals(), top_k=1, max_weight=1, rebalance_every=1,
                                    delisting_grace_sessions=2, delisting_haircut=0.0)
        self.assertGreater(result.metrics["delisted_settlements"], 0)
        settled = result.trades.loc[result.trades.status == "delisted_settlement"]
        self.assertEqual(len(settled), 1)
        self.assertEqual(settled.iloc[0]["symbol"], "000001")
        self.assertEqual(result.metrics["unsettled_valuation_count"], 0)
        self.assertNotIn("000001", result.metrics["ending_holdings"])

    def test_delisting_haircut_reduces_recovered_cash(self):
        panel = self.panel.loc[~((self.panel["symbol"] == "000001") & (self.panel["date"] >= self.dates[3]))].copy()
        full = simulate_portfolio(panel, self.signals(), top_k=1, max_weight=1, rebalance_every=1,
                                  delisting_grace_sessions=2, delisting_haircut=0.0)
        cut = simulate_portfolio(panel, self.signals(), top_k=1, max_weight=1, rebalance_every=1,
                                 delisting_grace_sessions=2, delisting_haircut=0.5)
        self.assertGreater(cut.metrics["delisting_haircut_total"], 0)
        self.assertLess(cut.daily_returns["equity"].iloc[-1], full.daily_returns["equity"].iloc[-1])

    def test_partial_entry_keeps_book_at_top_k_and_reduces_turnover(self):
        board = price_panel(12, ("000001", "000002", "000003", "000004"))
        dates = sorted(board["date"].unique())
        rows = []
        for index, day in enumerate(dates[:-1]):
            order = ["000001", "000002", "000003", "000004"]
            rotate = index % 2
            for rank, symbol in enumerate(order[rotate:] + order[:rotate]):
                rows.append({"date": day, "symbol": symbol, "score": 10.0 - rank, "horizon": 5})
        signals = pd.DataFrame(rows)
        full = simulate_portfolio(board, signals, top_k=2, max_weight=1, rebalance_every=1, trade_step=1.0)
        stepped = simulate_portfolio(board, signals, top_k=2, max_weight=1, rebalance_every=1, trade_step=0.5)
        # Partial entries must never widen the book past the target count.
        self.assertLessEqual(stepped.daily_returns["holdings"].max(), 2)
        self.assertLessEqual(stepped.daily_returns["turnover"].sum(), full.daily_returns["turnover"].sum())

    def test_partial_entry_does_not_strand_exited_names(self):
        board = price_panel(12, ("000001", "000002", "000003", "000004"))
        dates = sorted(board["date"].unique())
        rows = []
        for index, day in enumerate(dates[:-1]):
            order = ["000001", "000002", "000003", "000004"]
            rotate = index % 3
            for rank, symbol in enumerate(order[rotate:] + order[:rotate]):
                rows.append({"date": day, "symbol": symbol, "score": 10.0 - rank, "horizon": 5})
        signals = pd.DataFrame(rows)
        stepped = simulate_portfolio(board, signals, top_k=2, max_weight=1, rebalance_every=1, trade_step=0.33)
        # Exits are immediate; a leftover partial exit would show up as a book
        # that drifts above top_k.
        self.assertLessEqual(stepped.daily_returns["holdings"].max(), 2)
        self.assertTrue((stepped.trades.loc[stepped.trades.status == "filled", "quantity"] > 0).all())

    def test_hold_buffer_reduces_turnover_without_changing_slot_count(self):
        board = price_panel(12, ("000001", "000002", "000003", "000004"))
        dates = sorted(board["date"].unique())
        rows = []
        for index, day in enumerate(dates[:-1]):
            # Rotate the leader each session so an unbuffered book trades constantly.
            order = ["000001", "000002", "000003", "000004"]
            rotate = index % 4
            ranked = order[rotate:] + order[:rotate]
            for rank, symbol in enumerate(ranked):
                rows.append({"date": day, "symbol": symbol, "score": 10.0 - rank, "horizon": 5})
        signals = pd.DataFrame(rows)
        plain = simulate_portfolio(board, signals, top_k=2, max_weight=1, rebalance_every=1, hold_buffer=0)
        buffered = simulate_portfolio(board, signals, top_k=2, max_weight=1, rebalance_every=1, hold_buffer=2)
        # Retention must actually change behaviour, not merely not break it.
        self.assertGreater(buffered.metrics["buffer_retained_orders"], 0)
        self.assertLess(buffered.daily_returns["turnover"].sum(), plain.daily_returns["turnover"].sum())
        # A buffer keeps incumbents; it must never widen the book beyond top_k.
        self.assertLessEqual(buffered.daily_returns["holdings"].max(), 2)


if __name__ == "__main__":
    unittest.main()
