"""Sina's two-part series: unadjusted bars and a separate factor table.

The properties below were each established by measurement on 2026-10-29 against
the BaoStock files already on disk, and each one had a wrong first version during
development that the assertion is written to catch:

* the factor table is a **step function** — interpolating between two factor
  dates invented intermediate values and turned a 1e-7 agreement into 0.3;
* adjusted price is ``raw / factor``, not ``raw * factor`` — multiplying gave a
  four-fold error and still "looked plausible" on a chart;
* a bar dated before the first factor date keeps that first factor rather than
  becoming NaN — Sina ships a ``1900-01-01`` sentinel row for exactly this;
* the session must not honour the OS proxy — Eastmoney's kline endpoint answered
  ``RemoteDisconnected`` through Clash's system proxy and HTTP 200 without it.
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant_stock import sina


def bars(*rows):
    frame = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def factors(*rows):
    frame = pd.DataFrame(rows, columns=["date", "factor"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values("date").reset_index(drop=True)


class FactorLookupTest(unittest.TestCase):
    def test_a_bar_takes_the_factor_in_force_on_its_own_date(self):
        table = factors(("2024-07-18", 1.08), ("2025-07-16", 1.05), ("2026-07-16", 1.0))
        frame = bars(("2024-07-17", 10, 10, 10, 10, 1),   # day before the first step
                     ("2024-07-18", 10, 10, 10, 10, 1),   # the step itself
                     ("2026-07-16", 10, 10, 10, 10, 1),   # the newest step
                     ("2026-10-28", 10, 10, 10, 10, 1))   # after the newest step
        result = sina.apply_factors(frame, table)
        self.assertEqual(result["factor"].tolist(), [1.08, 1.08, 1.0, 1.0])

    def test_a_bar_before_the_first_factor_keeps_that_factor(self):
        """Not NaN: Sina's 1900 sentinel is meant to cover pre-listing bars."""
        table = factors(("2020-01-01", 2.0), ("2026-07-16", 1.0))
        result = sina.apply_factors(bars(("2015-01-05", 10, 10, 10, 10, 1)), table)
        self.assertEqual(result["factor"].tolist(), [2.0])
        self.assertFalse(result["adj_close"].isna().any())

    def test_the_lookup_is_a_step_function_not_interpolation(self):
        """Between two factor dates the earlier one governs; nothing in between exists.

        2024-07-18 -> 1.08 and 2025-07-16 -> 1.05 are ~360 days apart. Linear
        interpolation would put a bar on 2024-12-31 near 1.065; the factor in
        force on that date is 1.08 and must not drift.
        """
        table = factors(("2024-07-18", 1.08), ("2025-07-16", 1.05), ("2026-07-16", 1.0))
        frame = bars(("2024-12-31", 10, 10, 10, 10, 1), ("2025-07-15", 10, 10, 10, 10, 1))
        result = sina.apply_factors(frame, table)
        self.assertEqual(result["factor"].tolist(), [1.08, 1.08])

    def test_an_empty_factor_table_means_no_corporate_action_ever(self):
        """A real answer, not a parse failure.

        ``sh689009`` returns ``{"total":0,"data":[]}`` while its bar series is
        perfectly normal — a listing that has never distributed anything. A
        factor of 1.0 through history is the correct model, and raising instead
        produced the single failure in a 5,535-symbol backfill.
        """
        table = factors(("1900-01-01", 1.0))
        frame = bars(("2026-10-27", 10, 10, 10, 10, 1), ("2026-10-28", 11, 11, 11, 11, 1))
        result = sina.apply_factors(frame, table)
        self.assertEqual(result["factor"].tolist(), [1.0, 1.0])
        pd.testing.assert_series_equal(result["adj_close"], frame["close"],
                                       check_names=False, check_dtype=False)

    def test_adjusted_price_divides_by_the_factor(self):
        """The newest factor is 1.0 and older ones are larger, so history moves down."""
        table = factors(("2015-01-01", 2.0), ("2026-07-16", 1.0))
        frame = bars(("2015-01-05", 20, 22, 18, 20, 1), ("2026-10-28", 10, 11, 9, 10, 1))
        result = sina.apply_factors(frame, table)
        self.assertAlmostEqual(result.loc[0, "adj_close"], 10.0)   # 20 / 2.0
        self.assertAlmostEqual(result.loc[1, "adj_close"], 10.0)   # 10 / 1.0

    def test_multiplying_by_the_factor_would_inflate_history(self):
        """Guards the direction: the wrong formula still produces a monotone series.

        During development ``raw * factor`` was tried first. It made history
        four times too large rather than obviously broken, so an assertion that
        only checks "adjusted differs from raw" would have passed.
        """
        table = factors(("2015-01-01", 2.0), ("2026-07-16", 1.0))
        frame = bars(("2015-01-05", 20, 20, 20, 20, 1))
        result = sina.apply_factors(frame, table)
        self.assertLess(result.loc[0, "adj_close"], frame.loc[0, "close"])


class ReferencePriceTest(unittest.TestCase):
    def pair(self, dates, closes, factor_values):
        frame = pd.DataFrame({"date": pd.to_datetime(dates), "close": closes,
                              "open": closes, "high": closes, "low": closes,
                              "volume": 1, "factor": factor_values})
        return sina.derive_reference_price(frame)

    def test_the_reference_price_is_the_previous_unadjusted_close(self):
        result = self.pair(["2026-10-26", "2026-10-27", "2026-10-28"],
                           [9.62, 9.82, 9.85], [1.0, 1.0, 1.0])
        self.assertTrue(np.isnan(result.loc[0, "preclose"]))   # nothing before it
        self.assertAlmostEqual(result.loc[1, "preclose"], 9.62)
        self.assertAlmostEqual(result.loc[2, "preclose"], 9.82)

    def test_an_ex_dividend_date_is_reconstructed_from_the_factor_step(self):
        """On an ex-date the reference price is *not* yesterday's close.

        Measured against BaoStock: carry-forward was wrong on exactly the 12
        ex-dates in 2835 sessions, by as much as 2.3%. Leaving those days NaN
        was the first answer, on the reasoning that the true value came only from
        a source that publishes it. That was too pessimistic: Sina's factor step
        *is* the distribution, and ``close * (factor[t]/factor[t-1])`` reproduces
        the exchange's reference price exactly. An earlier version of this test
        asserted the NaN.

        Here the factor falls 1.05 -> 1.0, a 4.76% distribution, so the
        reference price is 10.0 * (1.0/1.05) = 9.5238, not 10.0.
        """
        result = self.pair(["2026-07-15", "2026-07-16", "2026-07-17"],
                           [10.0, 9.5, 9.6], [1.05, 1.0, 1.0])
        self.assertAlmostEqual(result.loc[1, "preclose"], 10.0 * (1.0 / 1.05), places=9)
        self.assertAlmostEqual(result.loc[2, "preclose"], 9.5)      # ordinary day carries on

    def test_the_reconstruction_makes_the_raw_and_adjusted_returns_agree(self):
        """The property that makes the reconstruction exact rather than a guess.

        Sina defines ``adj_close = close / factor``, so the adjusted return and
        ``close/preclose - 1`` must be the same number on *every* row — including
        the ex-date, where carrying the previous close forward instead produces a
        visibly different (and wrong) return.
        """
        frame = pd.DataFrame({
            "date": pd.to_datetime(["2026-10-27", "2026-10-28", "2026-10-29"]),
            "close": [13.85, 14.01, 13.49], "open": [13.85, 14.01, 13.49],
            "high": [13.85, 14.01, 13.49], "low": [13.85, 14.01, 13.49],
            "volume": [1, 1, 1], "factor": [1.002863, 1.002863, 1.0],
        })
        factored = sina.apply_factors(frame, pd.DataFrame(
            {"date": pd.to_datetime(["1900-01-01", "2026-10-29"]),
             "factor": [1.002863, 1.0], "share": [1.0, 1.0]}))
        result = sina.derive_reference_price(factored)
        adjusted_return = factored["adj_close"] / factored["adj_close"].shift(1) - 1
        reconstructed = result["close"] / result["preclose"] - 1
        self.assertAlmostEqual(float(reconstructed.iloc[2]), float(adjusted_return.iloc[2]),
                               places=12)
        # And it is materially different from carrying the previous close.
        carried = float(result["close"].iloc[2] / result["close"].iloc[1] - 1)
        self.assertNotAlmostEqual(reconstructed.iloc[2], carried, places=4)

    def test_every_row_after_the_first_is_filled(self):
        result = self.pair(["2026-10-26", "2026-10-27", "2026-10-28", "2026-10-29"],
                           [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(int(result["preclose"].notna().sum()), 3)


class StoredSchemaTest(unittest.TestCase):
    def test_the_fetcher_emits_only_storage_columns(self):
        """Sina's working columns must not reach the parquet file.

        ``_fetch_pair`` builds ``factor`` and ``adj_*`` to derive adjusted
        prices. Returning them unchanged meant a symbol fetched through the Sina
        branch carried five columns a symbol fetched another way did not — 75 of
        89 files had diverged by the time this was noticed, which breaks any
        reader that assumes one schema.
        """
        from quant_stock.market_data import _fetch_pair
        frame = _fetch_pair("SSE:600036", "2026-10-01", "2026-10-28", "sina", 0)
        forbidden = {"factor", "adj_open", "adj_high", "adj_low", "adj_close"}
        self.assertFalse(forbidden & set(frame.columns),
                         f"working columns leaked into the stored frame: {forbidden & set(frame.columns)}")
        self.assertIn("raw_close", frame.columns)
        self.assertIn("close", frame.columns)


class DataRawBuilderTest(unittest.TestCase):
    """``data._sina_daily`` writes into ``data/raw``, which has its own rules.

    Three defects were found there on 2026-10-29 and each one is silent: the
    file still opens, still has the right row count, and still carries the
    right prices. Only a reader that depends on the specific property notices.
    """

    def build(self, start="2026-10-26", end="2026-10-28", adjust="qfq"):
        from quant_stock.data import _sina_daily
        return _sina_daily("000002", start, end, adjust)

    def test_the_reference_price_survives_a_one_row_window(self):
        """An incremental request starts at the last stored session.

        ``derive_reference_price`` shifts the frame, so trimming to the window
        before deriving leaves the window's only row with nothing to carry from
        and writes NaN. Measured on 000002: the newest session lost
        ``raw_preclose`` while Sina reports it fine. The shift must therefore
        run on the full series, and the trim afterwards.
        """
        frame = self.build(start="2026-10-28", end="2026-10-28")
        self.assertEqual(len(frame), 1)
        self.assertTrue(pd.notna(frame.loc[0, "raw_preclose"]),
                        "a one-row window lost the reference price")

    def test_halted_sessions_keep_the_symbol_and_stay_in_date_order(self):
        """``restore_suspended_days`` builds its halted rows from Sina's own columns.

        It knows nothing about ``symbol`` or ``raw_*``, so those rows arrive with
        NaN identity. ``_merge_with_stored`` sorts by ``["symbol", "date"]`` and
        pandas puts NaN last — every suspended session then lands after the
        newest real bar and the file is no longer in date order. Measured on
        600000: 32 halted rows, all ordered after 2026-10-28.
        """
        frame = self.build(start="2015-01-01", end="2026-10-28")
        self.assertTrue(frame["date"].is_monotonic_increasing, "file is not in date order")
        self.assertEqual(int(frame["symbol"].isna().sum()), 0,
                         "halted rows were written without a symbol")
        self.assertGreater(int((frame["tradestatus"] == 0).sum()), 0,
                           "the fixture must contain halted sessions to be meaningful")

    def test_working_columns_do_not_reach_the_stored_file(self):
        """``factor``/``adj_*`` are Sina's working state, not a storage schema."""
        frame = self.build(start="2026-10-20", end="2026-10-28")
        forbidden = {"factor", "adj_open", "adj_high", "adj_low", "adj_close"}
        self.assertFalse(forbidden & set(frame.columns),
                         f"working columns leaked: {forbidden & set(frame.columns)}")

    def test_a_requested_unadjusted_series_equals_the_raw_columns(self):
        """``adjust=""`` must not silently return adjusted prices."""
        frame = self.build(start="2026-10-20", end="2026-10-28", adjust="")
        for column in ("open", "high", "low", "close"):
            pd.testing.assert_series_equal(frame[column], frame[f"raw_{column}"],
                                           check_names=False, check_dtype=False)


class CoverageTest(unittest.TestCase):
    def test_bse_is_not_supported(self):
        self.assertFalse(sina.supports("BSE"))
        self.assertTrue(sina.supports("SSE"))
        self.assertTrue(sina.supports("SZSE"))

    def test_provider_code_maps_exchange_to_prefix(self):
        self.assertEqual(sina.provider_code("SSE:600000"), "sh600000")
        self.assertEqual(sina.provider_code("SZSE:000001"), "sz000001")
        self.assertEqual(sina.provider_code("600000", "SSE"), "sh600000")

    def test_an_unknown_exchange_is_an_error_not_a_guess(self):
        with self.assertRaises(ValueError):
            sina.provider_code("600000")


def load_backfill_module():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "backfill_sina", Path(__file__).resolve().parents[1] / "scripts" / "backfill_sina.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CurrentRiskStatusTest(unittest.TestCase):
    """``is_st`` is a current-state label; only the newest row may carry it."""

    def frame(self):
        return pd.DataFrame({"date": pd.to_datetime(["2015-01-05", "2026-10-27", "2026-10-28"]),
                             "is_st": [np.nan, np.nan, np.nan]})

    def test_a_risk_warned_name_labels_only_the_newest_session(self):
        """History stays unknown because today's name is not a history.

        600003 is still recorded as "ST东北高" although it delisted in 2010;
        applying that name backwards would flag its every 2015 bar as risk-warned.
        """
        result = load_backfill_module().label_current_risk_status(self.frame(), "*ST九鼎")
        self.assertTrue(np.isnan(result.loc[0, "is_st"]), "history must not be labelled")
        self.assertTrue(np.isnan(result.loc[1, "is_st"]))
        self.assertEqual(result.loc[2, "is_st"], 1.0)

    def test_a_clean_name_labels_the_newest_session_zero_not_blank(self):
        """"Known clean" and "unknown" are different states for the candidate filter."""
        result = load_backfill_module().label_current_risk_status(self.frame(), "浦发银行")
        self.assertEqual(result.loc[2, "is_st"], 0.0)

    def test_a_missing_name_leaves_the_newest_row_unknown(self):
        """No name is no evidence; do not silently mark a security as clean."""
        result = load_backfill_module().label_current_risk_status(self.frame(), None)
        self.assertTrue(np.isnan(result.loc[2, "is_st"]))


class SessionTest(unittest.TestCase):
    def test_the_session_ignores_the_operating_system_proxy(self):
        """Domestic endpoints through an overseas exit come back disconnected."""
        session = sina._session()
        self.assertFalse(session.trust_env)


class ComparisonTest(unittest.TestCase):
    def reference(self):
        return pd.DataFrame({
            "date": pd.to_datetime(["2026-10-26", "2026-10-27"]),
            "close": [9.6, 9.8], "raw_close": [9.6, 9.8],
        })

    def test_identical_series_agree(self):
        candidate = pd.DataFrame({"date": pd.to_datetime(["2026-10-26", "2026-10-27"]),
                                  "close": [9.6, 9.8], "raw_close": [9.6, 9.8]})
        result = sina.compare_with_baostock(candidate, self.reference())
        self.assertEqual(result["overlap"], 2)
        self.assertTrue(result["adjusted_agrees"])
        self.assertTrue(result["raw_agrees"])

    def test_a_one_percent_gap_is_reported_as_disagreement(self):
        """0.073% is the measured real-world gap and must not pass as agreement."""
        candidate = pd.DataFrame({"date": pd.to_datetime(["2026-10-26", "2026-10-27"]),
                                  "close": [9.6, 9.8 * 1.01], "raw_close": [9.6, 9.8]})
        result = sina.compare_with_baostock(candidate, self.reference())
        self.assertFalse(result["adjusted_agrees"])
        self.assertGreater(result["adjusted_max_rel"], 1e-3)

    def test_the_long_form_from_fetch_pair_is_accepted(self):
        """``fetch_pair`` yields adj_close beside close; the stored form is close beside raw_close."""
        candidate = pd.DataFrame({"date": pd.to_datetime(["2026-10-26"]),
                                  "adj_close": [9.6], "close": [9.6]})
        result = sina.compare_with_baostock(candidate, self.reference().iloc[[0]])
        self.assertEqual(result["overlap"], 1)
        self.assertTrue(result["adjusted_agrees"])


class BackfillQueueTest(unittest.TestCase):
    """The queue must ask "is this row correct", not only "is this row recent"."""

    def test_a_current_and_complete_symbol_is_skipped(self):
        meta = {"end_date": "2026-10-29", "missing_execution_fields_at_latest": []}
        self.assertTrue(load_backfill_module()._already_current(meta, pd.Timestamp("2026-10-29")))

    def test_a_current_but_incomplete_symbol_is_requeued(self):
        """The bug this pins: a blank newest-row field looked "already current".

        000878 and 688563 both reached 2026-10-29 with a NaN ``preclose`` — the
        ex-date case ``derive_reference_price`` used to leave blank. Their end
        date matched, so the queue dropped them and re-running the backfill
        could not repair them; the fix had to be applied by hand.
        """
        meta = {"end_date": "2026-10-29", "missing_execution_fields_at_latest": ["preclose"]}
        self.assertFalse(load_backfill_module()._already_current(meta, pd.Timestamp("2026-10-29")))

    def test_an_absent_manifest_entry_is_always_fetched(self):
        self.assertFalse(load_backfill_module()._already_current(None, pd.Timestamp("2026-10-29")))

    def test_a_stale_symbol_is_requeued(self):
        meta = {"end_date": "2026-10-28", "missing_execution_fields_at_latest": []}
        self.assertFalse(load_backfill_module()._already_current(meta, pd.Timestamp("2026-10-29")))


if __name__ == "__main__":
    unittest.main()
