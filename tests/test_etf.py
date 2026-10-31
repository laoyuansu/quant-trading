"""The fund track exists to repair two defects the provider will not.

Both are silent. An uncorrected split shows up as one plausible-looking bad day
inside a long series, not as an error; a risk-warning flag filled with 1 for
every fund makes purchases impossible without ever raising anything. These
tests pin the repairs, because a regression in either would be invisible in a
summary that only reports row counts.
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quant_stock.etf import (
    SPLIT_THRESHOLD, _provider_code, correct_corporate_actions, is_fund,
    sanitize_risk_warning,
)


def _frame(closes, precloses, volumes=None):
    dates = pd.bdate_range("2025-08-25", periods=len(closes))
    return pd.DataFrame({
        "date": dates, "open": closes, "high": closes, "low": closes,
        "close": closes, "preclose": precloses,
        "volume": volumes or [1000.0] * len(closes),
        "amount": [1.0] * len(closes), "tradestatus": 1, "is_st": 0,
    })


class CorporateActionTests(unittest.TestCase):
    """513770 halved its share price on 2025-09-01; left alone that is a -49% day."""

    def setUp(self):
        self.frame = _frame(
            closes=[1.219, 1.211, 1.194, 1.176, 1.178, 0.599, 0.595],
            precloses=[1.179, 1.219, 1.211, 1.194, 1.176, 0.589, 0.599],
            volumes=[552.0, 559.0, 730.0, 1134.0, 687.0, 827.0, 857.0],
        )

    def test_the_split_is_found_and_labelled(self):
        _, events = correct_corporate_actions(self.frame)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["date"], "2025-09-01")
        self.assertEqual(events[0]["ratio"], 0.5)
        self.assertEqual(events[0]["kind"], "share_count_change")
        self.assertTrue(events[0]["corrected"])

    def test_preclose_equals_the_previous_corrected_close_afterward(self):
        """This is the property the repair exists to establish."""
        corrected, _ = correct_corporate_actions(self.frame)
        continuity = (corrected["preclose"] / corrected["close"].shift(1) - 1).abs()
        self.assertEqual(int(continuity.iloc[1:].gt(1e-9).sum()), 0)

    def test_the_split_day_keeps_the_return_the_provider_reported(self):
        """Adjusting must not invent a return on the event day itself.

        The provider's own pctChg is the ground truth here: it already accounts
        for the new share count, so a correct repair leaves that day's change at
        0.599/0.589-1 = +1.70%, not -49%.
        """
        corrected, _ = correct_corporate_actions(self.frame)
        change = corrected["close"].iloc[5] / corrected["close"].iloc[4] - 1
        self.assertAlmostEqual(change, 0.599 / 0.589 - 1, places=10)

    def test_volume_is_scaled_inversely_so_turnover_value_survives(self):
        """Halving the price without doubling the volume halved the money traded."""
        corrected, _ = correct_corporate_actions(self.frame)
        before = corrected["close"].iloc[4] * corrected["volume"].iloc[4]
        raw_before = self.frame["close"].iloc[4] * self.frame["volume"].iloc[4]
        self.assertAlmostEqual(before, raw_before, places=6)

    def test_a_series_without_events_is_returned_untouched(self):
        plain = _frame(closes=[1.0, 1.1, 1.2], precloses=[0.9, 1.0, 1.1])
        corrected, events = correct_corporate_actions(plain)
        self.assertEqual(events, [])
        np.testing.assert_allclose(corrected["close"].to_numpy(), plain["close"].to_numpy())

    def test_a_small_mismatch_is_recorded_but_not_rescaled(self):
        """Rounding noise must not be mistaken for a share-count change."""
        noisy = _frame(closes=[1.0, 1.1, 1.2], precloses=[0.9, 1.0, 1.1005])
        corrected, events = correct_corporate_actions(noisy)
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]["corrected"])
        self.assertEqual(events[0]["kind"], "small_mismatch_not_corrected")
        np.testing.assert_allclose(corrected["close"].to_numpy(), noisy["close"].to_numpy())

    def test_two_events_compound_backwards(self):
        """A second split must be applied on top of the first, not instead of it."""
        frame = _frame(
            closes=[2.0, 2.0, 1.0, 1.0, 0.5, 0.5],
            precloses=[2.0, 2.0, 1.0, 1.0, 0.5, 0.5],
        )
        corrected, events = correct_corporate_actions(frame)
        self.assertEqual(len(events), 2)
        self.assertAlmostEqual(corrected.attrs["cumulative_adjustment"], 0.25)
        continuity = (corrected["preclose"] / corrected["close"].shift(1) - 1).abs()
        self.assertEqual(int(continuity.iloc[1:].gt(1e-9).sum()), 0)

    def test_integer_volume_survives_a_fractional_share_ratio(self):
        """510300 shipped integer volume and died on the assignment.

        A share-count change scales volume by a non-integer factor, so an int64
        column cannot hold the result. 513770 happened to arrive float, which is
        why this went unnoticed until a second fund was downloaded.
        """
        frame = _frame(closes=[2.0, 2.0, 1.0], precloses=[2.0, 2.0, 1.0])
        frame["volume"] = pd.Series([1000, 1000, 1000], dtype="int64")
        corrected, events = correct_corporate_actions(frame)
        self.assertTrue(events)
        self.assertTrue(pd.api.types.is_float_dtype(corrected["volume"]))
        # The pre-event volume must be scaled by the inverse of the 0.5 ratio.
        self.assertAlmostEqual(float(corrected["volume"].iloc[1]), 2000.0, places=6)

    def test_threshold_is_documented_and_not_subverted(self):
        self.assertLess(SPLIT_THRESHOLD, 0.5)
        self.assertGreater(SPLIT_THRESHOLD, 0)


class RiskWarningTests(unittest.TestCase):
    """Every ETF probed reports isST=1 from 2026-01-05; a fund cannot be ST."""

    def test_nonzero_flags_are_cleared_and_counted(self):
        frame = _frame(closes=[1.0, 1.0, 1.0], precloses=[1.0, 1.0, 1.0])
        frame["is_st"] = [0.0, 1.0, 1.0]
        cleaned, report = sanitize_risk_warning(frame)
        self.assertEqual(report["raw_nonzero_rows"], 2)
        self.assertEqual(report["first_raw_nonzero"], str(frame["date"].iloc[1].date()))
        self.assertTrue((cleaned["is_st"] == 0).all())

    def test_the_raw_value_is_kept_so_the_override_is_auditable(self):
        """An override nobody can see afterwards is indistinguishable from data."""
        frame = _frame(closes=[1.0, 1.0], precloses=[1.0, 1.0])
        frame["is_st"] = [0.0, 1.0]
        cleaned, _ = sanitize_risk_warning(frame)
        self.assertIn("is_st_raw", cleaned)
        self.assertEqual(float(cleaned["is_st_raw"].iloc[1]), 1.0)

    def test_a_clean_series_reports_zero_rather_than_an_absent_field(self):
        frame = _frame(closes=[1.0, 1.0], precloses=[1.0, 1.0])
        _, report = sanitize_risk_warning(frame)
        self.assertEqual(report["raw_nonzero_rows"], 0)
        self.assertIsNone(report["first_raw_nonzero"])


class ExchangeMappingTests(unittest.TestCase):
    """The stock prefix rule maps a leading 5 to Shanghai, which is wrong for 15x."""

    def test_shenzhen_fund_families_go_to_sz(self):
        for code in ("159792", "159915", "161725"):
            self.assertTrue(_provider_code(code).startswith("sz."), code)

    def test_shanghai_fund_families_go_to_sh(self):
        for code in ("513770", "510300", "588000", "560000"):
            self.assertTrue(_provider_code(code).startswith("sh."), code)

    def test_an_ordinary_stock_code_is_refused(self):
        with self.assertRaises(Exception):
            _provider_code("600000")

    def test_fund_family_detection(self):
        self.assertTrue(is_fund("513770"))
        self.assertTrue(is_fund("159792"))
        self.assertFalse(is_fund("600519"))
        self.assertFalse(is_fund("000001"))


class SinaSourceTests(unittest.TestCase):
    """The Sina path, added when BaoStock's free endpoint was blacklisted.

    Only the provider-specific parts are exercised here; the two repairs above
    them are provider-independent and covered by their own tests.
    """

    def test_sina_code_joins_prefix_and_symbol(self):
        from quant_stock.etf import _sina_code
        self.assertEqual(_sina_code("510300"), "sh510300")
        self.assertEqual(_sina_code("159792"), "sz159792")

    def test_the_sina_frame_carries_the_fields_the_repairs_read(self):
        """``preclose`` is derived because Sina does not publish it.

        ``correct_corporate_actions`` compares ``preclose`` with the previous
        close to find a split, and ``sanitize_risk_warning`` reads ``is_st``.
        Sina supplies neither, so both are built in ``_query_raw_sina`` and in
        ``download``; if either were dropped the repairs would silently do
        nothing while still reporting success.
        """
        from quant_stock.etf import _query_raw_sina
        frame = _query_raw_sina("510300", "2026-10-20", "2026-10-29")
        self.assertIn("preclose", frame)
        self.assertIn("close", frame)
        self.assertIn("tradestatus", frame)
        # ``preclose`` is derived over the whole series before trimming, so even
        # the window's first row carries one. Deriving after trimming blanked it
        # and, worse, hid a split that landed on that row.
        self.assertTrue(frame["preclose"].notna().all())
        self.assertAlmostEqual(float(frame["preclose"].iloc[-1]),
                               float(frame["close"].iloc[-2]), places=9)

    def test_a_split_is_visible_through_the_share_count_column(self):
        """Sina reports a fund split only in the factor table's share count.

        ``factor`` (field ``f``) is 1.0 across 513770's 1:2 split; the share
        count (field ``s``) runs 2.0 before and 1.0 after. Defining ``preclose``
        as ``close.shift(1)`` — which the migration originally did — makes the
        detected ratio identically 1, so the -49% day passed through untouched.
        This pins the reconstruction against BaoStock's own published preclose.
        """
        from quant_stock.etf import _query_raw_sina
        frame = _query_raw_sina("513770", "2025-08-25", "2025-09-05")
        row = frame.loc[frame["date"].eq(pd.Timestamp("2025-09-01"))].iloc[0]
        self.assertAlmostEqual(float(row["preclose"]), 0.589, places=9)

    def test_a_stock_code_is_refused_without_a_provider_round_trip(self):
        """The type check must survive the loss of the metadata endpoint."""
        from quant_stock.etf import download
        with self.assertRaises(Exception):
            download("600519", provider="sina")


class SeparationTests(unittest.TestCase):
    """A fund inside the stock cross-section is a different strategy, not a wider one."""

    def test_etf_module_never_writes_into_the_stock_panel(self):
        from pathlib import Path
        import quant_stock.etf as etf
        from quant_stock.data import DEFAULT_RAW_DIR
        # The fund directory may also be called "raw", so compare the parent:
        # what matters is that it is not the directory `load_panel` globs.
        self.assertNotEqual(Path(etf.ETF_RAW_DIR).resolve(), Path(DEFAULT_RAW_DIR).resolve())
        self.assertIn("etf", Path(etf.ETF_RAW_DIR).parts)
        parts = Path(etf.ETF_RAW_DIR).parts
        self.assertEqual(parts[-2:], ("etf", "raw"))
        self.assertIn("etf", str(etf.OUTPUT))

    def test_the_inventory_excludes_funds_and_names_the_reason(self):
        """The exclusion is deliberate; this pins the intent against a silent widening."""
        from pathlib import Path
        import pandas as pd
        excluded = Path(__file__).resolve().parents[1] / "data" / "market_inventory" / "excluded.csv"
        if not excluded.exists():
            self.skipTest("名录尚未生成")
        frame = pd.read_csv(excluded, dtype=str)
        row = frame.loc[frame["code"].eq("sh.513770")]
        self.assertEqual(len(row), 1, "513770 应仍在 excluded.csv 中，不应被并入股票名录")
        self.assertIn("not a declared stock", str(row["exclusion_reason"].iloc[0]))


if __name__ == "__main__":
    unittest.main()
