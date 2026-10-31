"""Contracts that keep the phase-one fifteen frozen while allowing a wider set.

The twelve archived experiments were trained on exactly ``BASE_FEATURES``. If a
later edit changed what those fifteen columns mean, every stored number keeps
its label but stops describing the same thing. These tests are the guard rail.
"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quant_stock.features import (
    BASE_FEATURES, EXTENDED_FEATURES, FEATURE_SETS, FEATURES,
    build_dataset, build_features, resolve_feature_set,
)

WORKSPACE = Path(__file__).resolve().parents[1]
ARCHIVE = WORKSPACE / "outputs" / "research" / "source_snapshots"


def synthetic_panel(sessions: int = 160, symbols: int = 3) -> pd.DataFrame:
    """A deterministic panel with no gaps, so window arithmetic is checkable."""
    dates = pd.bdate_range("2022-01-03", periods=sessions)
    frames = []
    for number in range(symbols):
        generator = np.random.default_rng(1000 + number)
        close = 10.0 * np.cumprod(1 + generator.normal(0.0004, 0.012, sessions))
        high = close * (1 + generator.uniform(0.001, 0.02, sessions))
        low = close * (1 - generator.uniform(0.001, 0.02, sessions))
        opening = low + (high - low) * generator.uniform(0.1, 0.9, sessions)
        volume = generator.uniform(1e6, 5e6, sessions)
        frames.append(pd.DataFrame({
            "symbol": f"{number + 1:06d}", "date": dates,
            "open": opening, "high": high, "low": low, "close": close,
            "volume": volume, "amount": close * volume,
            "turnover": generator.uniform(0.5, 4.0, sessions),
            "tradestatus": 1, "is_st": 0,
        }))
    return pd.concat(frames, ignore_index=True)


class FrozenBaseTests(unittest.TestCase):
    def test_base_list_is_the_phase_one_fifteen(self):
        self.assertEqual(len(BASE_FEATURES), 15)
        self.assertEqual(BASE_FEATURES[:5], ["ret_1", "ret_5", "ret_10", "ret_20", "ret_60"])
        self.assertEqual(FEATURES, BASE_FEATURES)

    def test_default_call_matches_base_call(self):
        panel = synthetic_panel()
        implied = build_features(panel)
        explicit = build_features(panel, feature_set="base")
        pd.testing.assert_frame_equal(implied, explicit)

    def test_base_matches_archived_module_bit_for_bit(self):
        """Guards against a silent change in what the fifteen mean.

        The archived copy is the module that actually produced the stored
        artifacts. Numerical equality on shared columns is the only evidence
        that the frozen set is still the same function of the same inputs.
        """
        archived = sorted(ARCHIVE.glob("*/features.py"))
        if not archived:
            self.skipTest("没有归档的特征模块可对照。")
        spec = importlib.util.spec_from_file_location("archived_features", archived[-1])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(list(module.FEATURES), BASE_FEATURES)
        panel = synthetic_panel()
        old = module.build_features(panel)
        new = build_features(panel, feature_set="base")
        self.assertEqual(len(old), len(new))
        merged = new[["date", "symbol", *BASE_FEATURES]].merge(
            old[["date", "symbol", *BASE_FEATURES]], on=["date", "symbol"],
            suffixes=("_new", "_old"))
        self.assertEqual(len(merged), len(new))
        for column in BASE_FEATURES:
            worst = (merged[f"{column}_new"] - merged[f"{column}_old"]).abs().max()
            self.assertTrue(pd.isna(worst) or worst == 0.0,
                            f"{column} 与归档实现存在差异：{worst}")

    def test_extended_set_is_a_superset_of_base(self):
        self.assertTrue(set(BASE_FEATURES) < set(FEATURE_SETS["extended"]))
        self.assertEqual(FEATURE_SETS["extended"][:15], BASE_FEATURES)
        self.assertEqual(len(EXTENDED_FEATURES), len(set(EXTENDED_FEATURES)))


class ExtendedFeatureTests(unittest.TestCase):
    def setUp(self):
        self.panel = synthetic_panel()
        self.extended = build_features(self.panel, feature_set="extended")

    def test_every_declared_column_exists_and_is_finite_where_required(self):
        columns = FEATURE_SETS["extended"]
        missing = [column for column in columns if column not in self.extended]
        self.assertEqual(missing, [])
        self.assertEqual(int(self.extended[columns].isna().sum().sum()), 0)

    def test_extended_needs_more_history_than_base(self):
        """Longer windows must drop early rows instead of faking them."""
        base_rows = len(build_features(self.panel, feature_set="base"))
        self.assertLess(len(self.extended), base_rows)

    def test_new_features_do_not_leak_the_future(self):
        """Recomputing on a truncated panel must reproduce the same values."""
        cutoff = pd.Timestamp("2022-06-30")
        truncated = self.panel.loc[self.panel["date"] <= cutoff]
        early = build_features(truncated, feature_set="extended")
        columns = FEATURE_SETS["extended"]
        shared = self.extended.merge(
            early[["date", "symbol", *columns]], on=["date", "symbol"], suffixes=("_full", "_cut"))
        self.assertGreater(len(shared), 0)
        for column in columns:
            worst = (shared[f"{column}_full"] - shared[f"{column}_cut"]).abs().max()
            self.assertTrue(pd.isna(worst) or worst < 1e-9,
                            f"{column} 在截断面板上重算不一致，说明用到了未来数据：{worst}")

    def test_gaps_are_handled_on_the_session_grid(self):
        """A missing session must not shrink a window into fewer observations.

        The strict reading is that it must invalidate it: a 20-session
        volatility spanning a hole is not the 20-session volatility the other
        rows have, and quietly computing it over 19 observations would make
        two rows of the same column incomparable. So the sessions inside the
        window are dropped, and the column recovers once the window has
        cleared the hole.
        """
        # Long enough that the 120-session window can clear the hole and still
        # leave usable rows: on a short panel a one-week suspension would wipe
        # the symbol out entirely, which is the behaviour under test below.
        panel = synthetic_panel(sessions=400)
        hole = (panel["symbol"] == "000001") & panel["date"].between("2022-06-01", "2022-06-10")
        holed = panel.loc[~hole]
        features = build_features(holed, feature_set="extended")
        symbol_rows = features.loc[features["symbol"] == "000001"]
        self.assertFalse(symbol_rows.empty)
        # Inside the longest window that spans the hole: nothing usable.
        self.assertTrue(symbol_rows.loc[symbol_rows["date"] <= "2022-08-31"].empty)
        # Once every window has cleared the hole, values return and are finite.
        recovered = symbol_rows.loc[symbol_rows["date"] >= "2022-10-01"]
        self.assertFalse(recovered.empty)
        for column in ("volatility_20", "volatility_60", "ret_120"):
            self.assertTrue(np.isfinite(recovered[column]).all(), column)

    def test_short_history_after_a_suspension_yields_no_rows(self):
        """The cost of the strict reading, asserted so it cannot surprise later.

        Requiring the full 120-session window means a symbol whose panel is too
        short to clear a suspension contributes nothing at all — no rows, not
        degraded rows. On the real 2015-2026 panel this costs 3.6% of rows
        (157,927 -> 152,195) and no symbol; the failure mode only bites on
        short panels.
        """
        panel = synthetic_panel(sessions=160)
        hole = (panel["symbol"] == "000001") & panel["date"].between("2022-06-01", "2022-06-10")
        holed = panel.loc[~hole]
        # The untouched symbols keep contributing under either set; only the
        # suspended one loses every row.
        base = build_features(holed, feature_set="base")
        extended = build_features(holed, feature_set="extended")
        self.assertGreater((base["symbol"] == "000001").sum(), 0)
        self.assertEqual((extended["symbol"] == "000001").sum(), 0)
        self.assertGreater((extended["symbol"] != "000001").sum(), 0)

    def test_shadow_features_are_bounded(self):
        for column in ("upper_shadow", "lower_shadow"):
            values = self.extended[column].dropna()
            self.assertGreaterEqual(float(values.min()), -1e-9)
            self.assertLessEqual(float(values.max()), 1 + 1e-9)

    def test_missing_amount_and_turnover_fall_back(self):
        """Older downloads may lack these columns; they must not drop every row."""
        slim = self.panel.drop(columns=["amount", "turnover"])
        features = build_features(slim, feature_set="extended")
        self.assertGreater(len(features), 0)
        self.assertTrue(np.isfinite(features["amount_ratio_20"]).any())
        self.assertTrue(np.isfinite(features["turnover_ratio_20"]).any())

    def test_momentum_style_model_still_uses_base_columns(self):
        """``momentum`` scores off two base columns; the wider set must not break it."""
        dataset = build_dataset(self.panel, horizon=5, feature_set="extended")
        self.assertIn("ret_20", dataset)
        self.assertIn("ret_5", dataset)


class ResolveFeatureSetTests(unittest.TestCase):
    def test_none_is_the_base_set(self):
        self.assertEqual(resolve_feature_set(None), ("base", BASE_FEATURES))

    def test_case_and_whitespace_are_ignored(self):
        label, columns = resolve_feature_set("  Extended ")
        self.assertEqual(label, "extended")
        self.assertEqual(columns, FEATURE_SETS["extended"])

    def test_explicit_list_is_accepted_and_labelled(self):
        wanted = ["ret_1", "volatility_20"]
        label, columns = resolve_feature_set(wanted)
        self.assertEqual(columns, wanted)
        self.assertEqual(label, "columns:ret_1,volatility_20")

    def test_a_label_can_be_fed_back_in(self):
        """The label is written into frozen settings and read back to score.

        A label that only works as output would make those settings unusable:
        ``generate_latest`` resolves the feature set from the run's own plan.
        """
        wanted = ["ret_1", "ret_5", "volume_ratio_20"]
        label, columns = resolve_feature_set(wanted)
        again_label, again_columns = resolve_feature_set(label)
        self.assertEqual(again_label, label)
        self.assertEqual(again_columns, columns)

    def test_named_label_round_trips(self):
        for name in ("base", "extended"):
            label, columns = resolve_feature_set(name)
            self.assertEqual(resolve_feature_set(label), (label, columns))

    def test_column_order_is_part_of_the_identity(self):
        """A fitted estimator scores by position, so order must not be glossed."""
        first, _ = resolve_feature_set(["ret_1", "ret_5"])
        second, _ = resolve_feature_set(["ret_5", "ret_1"])
        self.assertNotEqual(first, second)

    def test_bare_comma_list_is_accepted(self):
        label, columns = resolve_feature_set("ret_1,ret_5")
        self.assertEqual(columns, ["ret_1", "ret_5"])
        self.assertEqual(label, "columns:ret_1,ret_5")

    def test_unknown_name_is_refused(self):
        with self.assertRaises(ValueError):
            resolve_feature_set("alpha158")

    def test_unknown_column_is_refused(self):
        with self.assertRaises(ValueError):
            resolve_feature_set(["ret_1", "not_a_feature"])

    def test_empty_list_is_refused(self):
        with self.assertRaises(ValueError):
            resolve_feature_set([])


if __name__ == "__main__":
    unittest.main()
