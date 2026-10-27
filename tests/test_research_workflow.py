from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant_stock import research as r


class ResearchWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary_root = r.PROJECT_ROOT / ".tmp"
        temporary_root.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def candidate_file(self):
        output = self.root / "research"
        output.mkdir()
        pd.DataFrame([{"symbol": "000001", "horizon": 5, "signal_date": "2026-10-23",
                       "earliest_execution_date": "2026-10-26", "planned_exit_date": "2026-11-02",
                       "score": .02, "raw_close": np.nan, "status": "等待", "research_gate": "failed"}]).to_csv(output / "latest_candidates.csv", index=False)
        return output

    def test_plan_is_finite_and_contains_three_horizons_and_model_families(self):
        plan = r.experiment_plan()
        self.assertEqual(len(plan), 12)
        self.assertLessEqual(len(plan), r.EXPERIMENT_LIMIT)
        self.assertEqual({p["horizon"] for p in plan}, {5, 10, 20})
        self.assertEqual({p["model_kind"] for p in plan}, {"momentum", "ridge", "lightgbm"})

    def test_null_cached_metrics_cannot_pass_or_crash_gate(self):
        row = {"execution_data_complete": True, "rank_ic": None, "excess_total_return": None,
               "strategy_sharpe_no_risk_free": None, "stale_valuation_count": None}
        result = r.research_gate(row, {"issues": []}, pd.DataFrame({"excess_total_return": [.1] * 4}))
        self.assertEqual(result["status"], "failed")

    def test_snapshot_handles_missing_values_and_is_idempotent(self):
        output = self.candidate_file()
        paper = self.root / "paper"
        first = r.record_forecast(output, paper)
        original = first.read_bytes()
        value = json.loads(original)
        self.assertIsNone(value["signals"][0]["raw_close"])
        self.assertEqual(r.record_forecast(output, paper), first)
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual(len(pd.read_csv(paper / "forecasts.csv")), 1)

    def test_snapshot_index_recovers_without_overwriting_prediction(self):
        output = self.candidate_file()
        paper = self.root / "paper"
        snapshot = r.record_forecast(output, paper)
        original = snapshot.read_bytes()
        (paper / "forecasts.csv").unlink()
        r.record_forecast(output, paper)
        self.assertEqual(snapshot.read_bytes(), original)
        self.assertTrue((paper / "forecasts.csv").exists())

    def test_corrupt_snapshot_is_not_silently_accepted(self):
        output = self.candidate_file()
        paper = self.root / "paper"
        snapshot = r.record_forecast(output, paper)
        snapshot.write_text("{", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            r.record_forecast(output, paper)

    def test_data_and_calendar_revision_change_model_fingerprint(self):
        panel = pd.DataFrame({"symbol": ["000001"], "date": pd.to_datetime(["2026-10-23"]), "close": [10.0], "downloaded_at": ["before"]})
        original = r._fingerprint(panel)
        panel["downloaded_at"] = "after"
        self.assertEqual(r._fingerprint(panel), original)
        panel.attrs["market_calendar"] = pd.to_datetime(["2026-10-22", "2026-10-23"])
        self.assertNotEqual(r._fingerprint(panel), original)
        calendar_hash = r._fingerprint(panel)
        panel["close"] = 11.0
        self.assertNotEqual(r._fingerprint(panel), calendar_hash)

    def test_intraday_fetch_is_not_used_as_completed_close(self):
        clock = datetime(2026, 10, 26, 12, tzinfo=r.SHANGHAI)
        panel = pd.DataFrame({"symbol": ["000001"], "date": pd.to_datetime(["2026-10-23"]), "close": [10]})
        with patch.object(r, "now", return_value=clock), patch.object(r, "get_universe", return_value=(["000001"], {})), patch.object(r, "load_panel", return_value=panel) as loader, patch.object(r, "calendar_dates", return_value=pd.DatetimeIndex([])):
            r.research_panel({"end_date": "today"})
            self.assertEqual(loader.call_args.kwargs["end_date"], "20261025")

    def test_posthoc_and_mature_missing_data_are_not_future_waiting(self):
        output = self.candidate_file()
        paper = self.root / "paper"
        with patch.object(r, "now", return_value=datetime(2026, 10, 23, 18, tzinfo=r.SHANGHAI)):
            snapshot_path = r.record_forecast(output, paper)
        panel = pd.DataFrame({"symbol": ["000001"], "date": pd.to_datetime(["2026-11-03"]), "open": [10.0], "tradestatus": [1]})
        with patch.object(r, "research_panel", return_value=(panel, {})):
            result = r.replay_forecasts({}, paper)
        self.assertIn("缺少", result.iloc[0]["status"])
        self.assertFalse(bool(result.iloc[0]["is_actionable"]))
        # An imported historical record cannot later be reported as forward evidence.
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
        payload["recorded_at"] = "2026-10-26T10:00:00+08:00"
        snapshot_path.write_text(json.dumps(payload), encoding="utf-8")
        with patch.object(r, "research_panel", return_value=(panel, {})):
            result = r.replay_forecasts({}, paper)
        self.assertIn("事后", result.iloc[0]["status"])


class CoverageGapTests(unittest.TestCase):
    """An interrupted download must not silently shrink the cross-section."""

    def _panel(self, latest_symbols, prior_symbols):
        rows = [{"symbol": s, "date": pd.Timestamp("2026-10-23"), "close": 10.0} for s in prior_symbols]
        rows += [{"symbol": s, "date": pd.Timestamp("2026-10-26"), "close": 10.0} for s in latest_symbols]
        return pd.DataFrame(rows)

    def test_missing_latest_bars_are_reported(self):
        from quant_stock import cli
        panel = self._panel(["000001", "000002"], ["000001", "000002", "000003"])
        with patch.object(r, "get_universe", return_value=(["000001", "000002", "000003"], {})):
            gaps = cli._coverage_gaps(panel, {})
        self.assertEqual(gaps, ["000003"])

    def test_a_newly_listed_name_is_not_a_gap(self):
        # 000004 has no prior bar, so it was never part of the comparison set.
        from quant_stock import cli
        panel = self._panel(["000001", "000004"], ["000001"])
        with patch.object(r, "get_universe", return_value=(["000001", "000004"], {})):
            self.assertEqual(cli._coverage_gaps(panel, {}), [])

    def test_names_outside_the_universe_are_ignored(self):
        from quant_stock import cli
        panel = self._panel(["000001"], ["000001", "600000"])
        with patch.object(r, "get_universe", return_value=(["000001"], {})):
            self.assertEqual(cli._coverage_gaps(panel, {}), [])

    def test_complete_session_reports_nothing(self):
        from quant_stock import cli
        panel = self._panel(["000001", "000002"], ["000001", "000002"])
        with patch.object(r, "get_universe", return_value=(["000001", "000002"], {})):
            self.assertEqual(cli._coverage_gaps(panel, {}), [])


if __name__ == "__main__":
    unittest.main()
