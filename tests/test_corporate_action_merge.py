"""A refresh that crosses a corporate action must not splice two price scales.

BaoStock's forward-adjusted series is anchored at the *newest* price. That is
measured, not assumed: in all 66 stored files the last row's ``close`` equals
its unadjusted price to nine decimals, and across 002594's 2025-07-29 3-for-1
split the ``qfq / raw`` ratio steps by 3.0358 exactly at the ex-date. So when a
company splits or pays a dividend, the server re-bases the entire history, and
every previously stored row silently becomes a different number.

That is the one case a plain concatenate cannot handle. It was invisible to the
earlier verification because both sides of that comparison were downloaded after
the split — the "old" file was never actually old. This test builds the missing
case: a file stored *before* the event, refreshed *after* it.

The provider fake reproduces the anchor-at-latest behaviour, so the seam is a
property of the data, not of the test's arithmetic.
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

SESSIONS = 30
PHASE_ONE_END = 15      # last session downloaded before the split is known
SPLIT_SESSION = 20      # the ex-date
SPLIT_FACTOR = 0.5      # 2-for-1
PRICES = ["open", "high", "low", "close"]


def _raw_history(start: str, periods: int) -> pd.DataFrame:
    """Unadjusted history. Prices drift so a scale error cannot hide in a flat line."""
    dates = pd.bdate_range(start=start, periods=periods)
    close = pd.Series(range(periods), dtype=float) + 100.0
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": close, "high": close + 0.5, "low": close - 0.5, "close": close,
        "preclose": close.shift(1).fillna(close.iloc[0]),
        "volume": 1000.0, "amount": 200000.0, "adjustflag": "2",
        "turn": 0.1, "pctChg": 0.0, "tradestatus": "1", "isST": "0",
    })


def _provider(raw: pd.DataFrame, events: list[tuple[str, float]]):
    """Serve raw, or forward-adjusted against whatever events are known *now*.

    Forward adjustment anchors at the newest price: a row is multiplied by every
    event that happens after it, and by nothing for events that already passed.
    Adding an event therefore rescales all rows before it — which is precisely
    what the server did between the two phases of the test.
    """

    def query(symbol, start_date, end_date, adjust):
        start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
        dates = pd.to_datetime(raw["date"])
        window = raw.loc[(dates >= start) & (dates <= end)].reset_index(drop=True)
        if window.empty:
            raise ValueError(f"BaoStock returned no daily rows for {symbol}")
        if adjust:
            factor = pd.Series(1.0, index=window.index)
            row_dates = pd.to_datetime(window["date"])
            for event_date, ratio in events:
                factor[row_dates < pd.Timestamp(event_date)] *= ratio
            window = window.copy()
            for column in ("open", "high", "low", "close", "preclose"):
                window[column] = window[column] * factor
        return window

    return query


class CorporateActionMergeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw_dir = self.root / "raw"
        self.frame = _raw_history("2024-01-01", SESSIONS)
        self.dates = pd.bdate_range("2024-01-01", periods=SESSIONS)
        self.phase_one_end = str(self.dates[PHASE_ONE_END - 1].date())
        self.split_date = str(self.dates[SPLIT_SESSION - 1].date())
        self.final = str(self.dates[-1].date())

    def _download(self, end: str, events: list[tuple[str, float]],
                  incremental: bool, output_dir: Path | None = None) -> Path:
        # The login is patched as well: this test is about a price scale, and an
        # unpatched ``bs.login()`` would make it fail on a provider outage while
        # saying nothing about corporate actions.
        with ExitStack() as stack:
            stack.enter_context(patch.object(data, "_query_baostock_daily",
                                             side_effect=_provider(self.frame, events)))
            stack.enter_context(patch.object(data.bs, "login",
                                             return_value=SimpleNamespace(error_code="0", error_msg="")))
            stack.enter_context(patch.object(data, "_close_baostock_session"))
            return data.download_daily("600000", "2024-01-01", end,
                                       provider="baostock",
                                       output_dir=output_dir or self.raw_dir,
                                       incremental=incremental)

    def test_a_split_between_two_downloads_does_not_splice_scales(self):
        """The plan's acceptance condition, in the case that actually breaks it."""
        # Phase 1: the split has not happened yet, so history is unadjusted.
        self._download(self.phase_one_end, [], incremental=False)
        stored = pd.read_parquet(self.raw_dir / "600000_daily.parquet")
        self.assertEqual(float(stored["close"].iloc[0]), 100.0, (
            "precondition: before the split, qfq should equal raw"))

        # Phase 2: the company splits 2-for-1, then we refresh incrementally.
        self._download(self.final, [(self.split_date, SPLIT_FACTOR)], incremental=True)
        incremental = pd.read_parquet(self.raw_dir / "600000_daily.parquet")

        # Reference: what a single full download after the split produces.
        with tempfile.TemporaryDirectory() as other:
            full_dir = Path(other) / "raw"
            self._download(self.final, [(self.split_date, SPLIT_FACTOR)],
                           incremental=False, output_dir=full_dir)
            full = pd.read_parquet(full_dir / "600000_daily.parquet")

        columns = ["date", *PRICES]
        left = incremental[columns].reset_index(drop=True)
        right = full[columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right, check_dtype=False)

        # The fallback must be visible in the manifest, not silent. A run where
        # every symbol quietly took the expensive path would still be correct —
        # and would still have lost the speedup that is the point of incrementing.
        entry = data.json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))["files"]["600000"]
        self.assertEqual(entry["fetch_mode"], "anchor_reset")
        self.assertEqual(entry["request_start"], "2024-01-01", (
            "the manifest must still describe the full span the file covers"))

    def test_the_whole_series_moves_onto_the_new_anchor(self):
        """Not just the newly fetched rows: the stored ones must be re-based too."""
        self._download(self.phase_one_end, [], incremental=False)
        self._download(self.final, [(self.split_date, SPLIT_FACTOR)], incremental=True)
        stored = pd.read_parquet(self.raw_dir / "600000_daily.parquet")

        pre_split = stored[pd.to_datetime(stored["date"]) < pd.Timestamp(self.split_date)]
        self.assertEqual(len(pre_split), SPLIT_SESSION - 1)
        # Every row before the split carries the 0.5 factor, first one included.
        self.assertAlmostEqual(float(pre_split["close"].iloc[0]), 50.0, places=6)
        # ...and the last row is anchored at its own raw price.
        self.assertAlmostEqual(float(stored["close"].iloc[-1]), 129.0, places=6)

    def test_no_corporate_action_keeps_the_cheap_path(self):
        """A normal day must not trigger a full re-download."""
        self._download(self.phase_one_end, [], incremental=False)
        self._download(self.final, [], incremental=True)
        entry = data.json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))["files"]["600000"]
        self.assertEqual(entry["fetch_mode"], "incremental", (
            "a quiet day re-downloaded the whole history instead of extending it"))
        self.assertEqual(entry["requested_window_start"], self.phase_one_end)


if __name__ == "__main__":
    unittest.main()
