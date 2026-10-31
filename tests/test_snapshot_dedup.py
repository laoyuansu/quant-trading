"""Snapshots must key on content, not on when the request happened.

``_save_daily`` archived unconditionally: it hashed the *file it was about to
replace*, which always differed because ``downloaded_at`` was written into every
row. So re-requesting an unchanged range produced a fresh snapshot directory
every single time — measured at 109 MiB of snapshots against 15.6 MiB of data
for 66 files, 5.7 copies each. A full-market daily refresh would have added
roughly 1.4 GiB a day, and ``PHASE2_ALL_A_EVENTS.md`` forbids reclaiming that
space by deleting old snapshots.

The tests below pin both halves: an unchanged re-download archives nothing, and
a real change still archives. The second half matters as much as the first —
suppressing every archive would also make the first test pass.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from quant_stock import data


def _frame(start: str = "2024-01-02", days: int = 3, close: float = 10.0) -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=days)
    return pd.DataFrame({
        "symbol": "000001", "date": dates,
        "open": close, "high": close + 1, "low": close - 1, "close": close,
        "volume": 1000.0,
    })


class SnapshotDeduplicationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"

    def save(self, frame: pd.DataFrame) -> Path:
        return data._save_daily(frame, "000001", "baostock", "qfq", self.raw,
                                "2024-01-02", "2024-01-05")

    def snapshots(self) -> list[Path]:
        """Data snapshots only — ``snapshots/metadata`` archives the manifest itself."""
        folder = self.root / "snapshots"
        if not folder.exists():
            return []
        return [p for p in folder.glob("*") if p.is_dir() and p.name != "metadata"]

    def test_unchanged_redownload_archives_nothing(self):
        """The defect: identical data, different clock, a new snapshot every run."""
        self.save(_frame())
        before = self.snapshots()
        self.assertEqual(len(before), 0, "the first write has no predecessor to archive")

        # ``_utc_now`` advances between calls; that alone must not create a copy.
        self.save(_frame())
        self.save(_frame())
        self.assertEqual(self.snapshots(), before, (
            "re-saving identical data created snapshots; the archive is keyed on "
            "the timestamp, not the content"))

    def test_a_real_change_is_still_archived(self):
        """The other half: dedup must not swallow the history it exists to keep."""
        self.save(_frame(close=10.0))
        self.save(_frame(close=12.0))
        snapshots = self.snapshots()
        self.assertEqual(len(snapshots), 1, "a changed close must archive the old file")
        archived = pd.read_parquet(next(snapshots[0].glob("*.parquet")))
        self.assertEqual(archived["close"].iloc[0], 10.0)

    def test_gaining_a_row_counts_as_a_change(self):
        """A longer history is a content change even if every shared value matches."""
        self.save(_frame(days=3))
        self.save(_frame(days=4))
        self.assertEqual(len(self.snapshots()), 1)

    def test_provenance_stamp_does_not_decide_identity(self):
        """``downloaded_at`` stays in the file but not in the content digest."""
        stamp_a = _frame()
        stamp_a["downloaded_at"] = "2026-10-28T01:00:00+00:00"
        stamp_b = _frame()
        stamp_b["downloaded_at"] = "2026-10-29T09:30:00+00:00"
        self.assertEqual(data._content_digest(stamp_a), data._content_digest(stamp_b))

        changed = _frame(close=11.0)
        changed["downloaded_at"] = stamp_a["downloaded_at"].iloc[0]
        self.assertNotEqual(data._content_digest(stamp_a), data._content_digest(changed))

    def test_downloaded_at_survives_in_the_saved_file(self):
        """It is published as ``available_at``; dropping it would fail a guard open.

        ``conditions.evaluate_entry`` refuses a quote whose ``available_at`` is
        after the check time. With the column gone the lookup yields NaN, the
        branch is skipped, and a future quote would be accepted silently.
        """
        path = self.save(_frame())
        frame = pd.read_parquet(path)
        self.assertIn("downloaded_at", frame.columns)
        self.assertTrue(pd.notna(frame["downloaded_at"]).all())

    def test_manifest_records_the_archive_only_when_one_was_made(self):
        self.save(_frame(close=10.0))
        self.save(_frame(close=10.0))
        unchanged = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.assertIsNone(unchanged["files"]["000001"]["previous_snapshot"])

        self.save(_frame(close=11.0))
        changed = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.assertIsNotNone(changed["files"]["000001"]["previous_snapshot"])


if __name__ == "__main__":
    unittest.main()
