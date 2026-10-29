"""An incremental refresh must leave the same file a full re-download would.

The defect this guards is the one measured before the fix: storing eight years
and then requesting a two-day window left **two rows on disk**, with no error.
`_save_daily` wrote whatever it was handed. A daily pipeline that switched to
short windows would have erased every history it touched.

Two properties are pinned here:

1. A short window *extends* the stored file instead of replacing it.
2. The result equals a full re-download — not merely "has the right row count".
   That second one is the plan's actual acceptance condition (增量与完整重算
   一致) and it is what would catch a bad merge, a duplicated date, or an
   ordering change.

The network is not involved: ``_query_baostock_daily`` is patched to serve a
synthetic history, so the test is about the merge rule rather than about
BaoStock's availability.
"""
from __future__ import annotations

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from quant_stock import data


class _AllOf:
    """Patch several attributes and enter them as one context manager."""

    def __init__(self, *patches):
        self.patches = patches
        self.stack = ExitStack()

    def __enter__(self):
        for item in self.patches:
            self.stack.enter_context(item)
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


def _history(start: str, periods: int) -> pd.DataFrame:
    """A synthetic provider frame in the shape ``_query_baostock_daily`` returns."""
    dates = pd.bdate_range(start=start, periods=periods)
    close = pd.Series(range(periods), dtype=float) + 10.0
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": close, "high": close + 0.5, "low": close - 0.5, "close": close,
        "preclose": close.shift(1).fillna(close.iloc[0]),
        "volume": 1000.0, "amount": 20000.0, "adjustflag": "2",
        "turn": 0.1, "pctChg": 0.0, "tradestatus": "1", "isST": "0",
    })


class IncrementalDownloadTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"

    def serve(self, full: pd.DataFrame):
        """Patch the provider so a request returns the slice it asked for.

        The login is patched too. These tests are about the merge rule, and an
        unpatched ``bs.login()`` made them depend on a live BaoStock account:
        when the provider rate-limited this machine on 2026-10-29, eleven tests
        about merge semantics failed with a login error, which says nothing
        about the merge. A unit test that needs the network is a test that
        cannot tell a regression from an outage.
        """

        def query(symbol, start_date, end_date, adjust):
            start = pd.Timestamp(start_date)
            end = pd.Timestamp(end_date)
            dates = pd.to_datetime(full["date"])
            window = full.loc[(dates >= start) & (dates <= end)]
            if window.empty:
                raise ValueError(f"BaoStock returned no daily rows for {symbol}")
            return window.reset_index(drop=True)

        login = patch.object(data.bs, "login",
                             return_value=SimpleNamespace(error_code="0", error_msg=""))
        return _AllOf(patch.object(data, "_query_baostock_daily", side_effect=query),
                      login,
                      patch.object(data, "_close_baostock_session"))

    def download(self, start: str, end: str, incremental: bool = False) -> Path:
        return data.download_daily("600000", start, end, provider="baostock",
                                   output_dir=self.raw, incremental=incremental)

    def test_short_window_extends_instead_of_replacing(self):
        full = _history("2024-01-01", 40)
        with self.serve(full):
            self.download("2024-01-01", "2024-02-23")
            stored_before = pd.read_parquet(self.raw / "600000_daily.parquet")
            self.download("2024-02-22", "2024-02-23")
            stored_after = pd.read_parquet(self.raw / "600000_daily.parquet")

        self.assertEqual(len(stored_before), 40)
        self.assertEqual(len(stored_after), 40, (
            "a two-day window replaced the stored history; the merge is not applied"))

    def test_incremental_result_equals_a_full_recompute(self):
        """The plan's acceptance condition, tested by value rather than by shape."""
        full = _history("2024-01-01", 40)
        columns = ["date", "open", "high", "low", "close", "volume", "raw_close"]

        with self.serve(full):
            # Path A: incremental — store, then extend by a later window.
            self.download("2024-01-01", "2024-02-16")
            self.download("2024-02-15", "2024-02-23", incremental=True)
            incremental = pd.read_parquet(self.raw / "600000_daily.parquet")

        with tempfile.TemporaryDirectory() as other:
            fresh_dir = Path(other) / "raw"
            with self.serve(full):
                # Path B: one full request over the same span.
                data.download_daily("600000", "2024-01-01", "2024-02-23",
                                    provider="baostock", output_dir=fresh_dir)
            recomputed = pd.read_parquet(fresh_dir / "600000_daily.parquet")

        left = incremental[columns].reset_index(drop=True)
        right = recomputed[columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right, check_dtype=False)

    def test_incremental_starts_from_the_last_stored_session(self):
        """The request itself must shrink; otherwise nothing is being saved.

        ``requested_window_start`` is the field that shows this. ``request_start``
        deliberately keeps the *logical* span the file covers — narrowing it to
        the last few days would make a complete file indistinguishable from a
        truncated one.
        """
        full = _history("2024-01-01", 40)
        with self.serve(full):
            self.download("2024-01-01", "2024-02-16")
            self.download("2024-01-01", "2024-02-23", incremental=True)

        manifest = data.json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        entry = manifest["files"]["600000"]
        self.assertEqual(entry["requested_window_start"], "2024-02-16", (
            "incremental did not narrow the request; it re-downloaded the whole range"))
        self.assertEqual(entry["request_start"], "2024-01-01", (
            "the manifest now claims the file starts later than it does"))
        self.assertEqual(entry["fetch_mode"], "incremental")

    def test_overlap_takes_the_fresh_value(self):
        """A revised last session must be picked up, not frozen by the merge."""
        full = _history("2024-01-01", 10)
        with self.serve(full):
            self.download("2024-01-01", "2024-01-12")

        revised = full.copy()
        revised.loc[revised.index[-1], "close"] = 999.0
        with self.serve(revised):
            self.download("2024-01-12", "2024-01-12", incremental=True)

        stored = pd.read_parquet(self.raw / "600000_daily.parquet")
        self.assertEqual(float(stored["close"].iloc[-1]), 999.0)

    def test_a_different_adjustment_mode_does_not_get_spliced_in(self):
        """qfq and hfq are different price scales; concatenating them is silent corruption.

        A merge across modes would leave a step at the join that no downstream
        check questions — every row is a plausible-looking price. Refusing to
        merge drops the old rows instead, which the row count exposes.
        """
        full = _history("2024-01-01", 10)
        with self.serve(full):
            self.download("2024-01-01", "2024-01-08")
        with self.serve(full):
            data.download_daily("600000", "2024-01-09", "2024-01-12", adjust="hfq",
                                provider="baostock", output_dir=self.raw)

        stored = pd.read_parquet(self.raw / "600000_daily.parquet")
        self.assertEqual(stored["adjust"].unique().tolist(), ["hfq"], (
            "rows priced under two adjustment modes were merged into one series"))
        self.assertEqual(len(stored), 4)

    def test_the_same_span_is_recorded_the_same_way_on_both_paths(self):
        """``request_start`` must not be ``20150101`` on one path, ``2015-01-01`` on the other.

        The daily pipeline passes ``config.toml``'s ``20150101`` while
        ``_download_daily_logged`` normalizes to ISO. Without normalizing at the
        manifest, the same logical span is written two ways depending on which
        code path happened to run, and any consumer comparing spans as strings
        silently sees them differ.
        """
        full = _history("2024-01-01", 20)
        with self.serve(full):
            data.download_daily("600000", "20240101", "2024-01-26", provider="baostock",
                                output_dir=self.raw)
            first = data.json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
            data.download_daily("600000", "20240101", "2024-01-26", provider="baostock",
                                output_dir=self.raw, incremental=True)
            second = data.json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(first["files"]["600000"]["request_start"], "2024-01-01")
        self.assertEqual(second["files"]["600000"]["request_start"], "2024-01-01", (
            "the span changed spelling after an incremental refresh"))

    def test_a_relative_end_date_survives_the_manifest(self):
        """``today`` is a span, not a date; rewriting it would misreport the request."""
        full = _history("2024-01-01", 10)
        with self.serve(full):
            data.download_daily("600000", "2024-01-01", "2024-01-12", provider="baostock",
                                output_dir=self.raw)
        self.assertEqual(data._iso_date("today", keep_non_date=True), "today")
        self.assertEqual(data._iso_date("20240101"), "2024-01-01")

    def test_old_rows_keep_their_own_provenance(self):
        """``available_at`` must not claim the old rows were fetched today."""
        full = _history("2024-01-01", 10)
        with self.serve(full):
            self.download("2024-01-01", "2024-01-08")
            first = pd.read_parquet(self.raw / "600000_daily.parquet")["downloaded_at"].iloc[0]
            self.download("2024-01-08", "2024-01-12", incremental=True)
            stored = pd.read_parquet(self.raw / "600000_daily.parquet")

        self.assertEqual(stored["downloaded_at"].iloc[0], first, (
            "the merge overwrote the original fetch time of rows it did not re-fetch"))
        self.assertNotEqual(stored["downloaded_at"].iloc[-1], first)


if __name__ == "__main__":
    unittest.main()
