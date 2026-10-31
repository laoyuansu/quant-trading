"""A stalled feed must not read as a healthy run.

``_stale_symbols`` compares each symbol against the cohort's *own* newest bar,
which answers "is one name lagging the others". It cannot see every name
stopping at once: with all 66 frozen on the same day, each lag is zero and the
run reports ``stale_count: 0, ok: true``.

That is the failure an outage actually produces, and it is the dangerous one.
Measured 2026-10-29: both quote providers refused this machine, and a daily run
would have reported success while the paper ledger — the only forward evidence
for whether the strategy works — silently stopped accumulating.

``_cohort_freshness`` closes it by comparing the cohort against *today's*
calendar instead of against itself.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import importlib.util

import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("daily_run", WORKSPACE / "scripts" / "daily_run.py")
daily_run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(daily_run)


def _write_bars(directory: Path, symbol: str, last: str, sessions: int = 3) -> None:
    dates = pd.bdate_range(end=last, periods=sessions)
    pd.DataFrame({"date": dates, "close": 10.0}).to_parquet(directory / f"{symbol}_daily.parquet")


class CohortFreshnessTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.raw = Path(self.temp.name)
        patcher = patch.object(daily_run, "DEFAULT_RAW_DIR", self.raw)
        patcher.start()
        self.addCleanup(patcher.stop)
        # A fixed calendar so the test does not depend on the real one's coverage.
        calendar = pd.DatetimeIndex(pd.bdate_range("2026-01-01", "2026-12-31"))
        cal = patch.object(daily_run, "_calendar_lag", wraps=daily_run._calendar_lag)
        cal.start()
        self.addCleanup(cal.stop)
        from quant_stock import research
        research_patch = patch.object(research, "calendar_dates", return_value=calendar)
        research_patch.start()
        self.addCleanup(research_patch.stop)

    def test_a_cohort_frozen_together_is_reported_stale(self):
        """The case ``_stale_symbols`` structurally cannot see."""
        for symbol in ("000001", "000002", "000009"):
            _write_bars(self.raw, symbol, "2026-10-01")
        result = daily_run._cohort_freshness(["000001", "000002", "000009"],
                                             pd.Timestamp("2026-10-29"))
        self.assertEqual(result["newest"], "2026-10-01")
        self.assertGreaterEqual(result["lag_sessions"], daily_run.COHORT_LAG_LIMIT)
        self.assertTrue(result["stale"], "all symbols frozen together reported as fresh")

    def test_a_current_cohort_is_not_stale(self):
        for symbol in ("000001", "000002"):
            _write_bars(self.raw, symbol, "2026-10-28")
        result = daily_run._cohort_freshness(["000001", "000002"], pd.Timestamp("2026-10-29"))
        self.assertEqual(result["lag_sessions"], 1)
        self.assertFalse(result["stale"], (
            "one session behind is normal before the close; flagging it would "
            "train the reader to ignore the warning"))

    def test_weekends_do_not_read_as_a_stalled_feed(self):
        """A Friday bar checked on Monday is one session behind, not three."""
        _write_bars(self.raw, "000001", "2026-10-23")   # Friday
        result = daily_run._cohort_freshness(["000001"], pd.Timestamp("2026-10-26"))  # Monday
        self.assertEqual(result["lag_sessions"], 1)
        self.assertFalse(result["stale"])

    def test_no_readable_bars_is_reported_not_silently_fresh(self):
        result = daily_run._cohort_freshness(["000001"], pd.Timestamp("2026-10-29"))
        self.assertFalse(result["readable"])
        self.assertIsNone(result["lag_sessions"])

    def test_the_lag_accepts_a_plain_datetime(self):
        """``now()`` returns a datetime; only Timestamps have ``.normalize()``."""
        _write_bars(self.raw, "000001", "2026-10-28")
        result = daily_run._cohort_freshness(["000001"], pd.Timestamp("2026-10-29").to_pydatetime())
        self.assertIsNotNone(result["lag_sessions"], "a datetime argument crashed the check")

    def test_a_timezone_aware_today_still_compares_against_a_naive_calendar(self):
        """``research.now()`` is Shanghai-aware; the calendar is naive.

        ``pd.Timestamp(tz_aware).normalize()`` keeps its ``+08:00`` offset, and
        comparing that to ``calendar_dates()`` raises "Invalid comparison
        between dtype=datetime64[us] and Timestamp" instead of counting
        sessions. This is the shape ``main()`` actually passes — every test
        above hands in a naive Timestamp, which is why all of them passed while
        the live run recorded a TypeError in ``cohort_freshness`` and the
        stalled-feed warning was therefore never evaluated.
        """
        _write_bars(self.raw, "000001", "2026-10-28")
        aware = pd.Timestamp("2026-10-29", tz="Asia/Shanghai")
        result = daily_run._cohort_freshness(["000001"], aware)
        self.assertEqual(result["newest"], "2026-10-28")
        self.assertEqual(result["lag_sessions"], 1,
                         "a tz-aware today broke the comparison instead of counting sessions")
        self.assertFalse(result["stale"])

    def test_a_timezone_aware_today_still_detects_a_frozen_cohort(self):
        """The same coercion must not swallow the signal it exists to report."""
        for symbol in ("000001", "000002"):
            _write_bars(self.raw, symbol, "2026-10-01")
        result = daily_run._cohort_freshness(["000001", "000002"],
                                             pd.Timestamp("2026-10-29", tz="Asia/Shanghai"))
        self.assertTrue(result["stale"], "a frozen cohort reported fresh under a tz-aware today")


if __name__ == "__main__":
    unittest.main()
