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


class BudgetGuardTests(unittest.TestCase):
    """A batch that cannot fit the budget must refuse before the first training."""

    def setUp(self):
        temporary_root = r.PROJECT_ROOT / ".tmp"
        temporary_root.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.out = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def _settings(self, **overrides):
        settings = {"dataset": "fixture", "evaluation_start": "20210101",
                    "train_sessions": 756, "valid_sessions": 252,
                    "costs": {"cost_bps": 10, "slippage_bps": 5},
                    "feature_names": ["ret_1"], "config_id": "cfg", "source_snapshot": "snap"}
        settings.update(overrides)
        return settings

    def test_uncached_counts_only_what_would_train(self):
        planned = r.experiment_plan()[:3]
        settings = self._settings()
        key = r._experiment_key(planned[0], settings)
        artifact = self.out / "experiments" / planned[0]["experiment_id"] / key
        artifact.mkdir(parents=True)
        (artifact / "result.json").write_text("{}", encoding="utf-8")
        pending = r._uncached(planned, settings, self.out, set())
        self.assertEqual(pending, [item["experiment_id"] for item in planned[1:]])

    def test_interrupted_attempt_is_not_counted_twice(self):
        # A resume costs no new budget unit, so it must not push the batch over.
        planned = r.experiment_plan()[:2]
        settings = self._settings()
        started = {r._experiment_key(spec, settings) for spec in planned}
        self.assertEqual(r._uncached(planned, settings, self.out, started), [])

    def test_changed_fingerprint_makes_every_experiment_pending(self):
        # This is the trap: editing a hashed module reshapes all keys at once, so
        # a "re-run" is really a full retrain and must be refused when budget is short.
        planned = r.experiment_plan()
        before, after = self._settings(), self._settings(dataset="edited")
        key = r._experiment_key(planned[0], before)
        artifact = self.out / "experiments" / planned[0]["experiment_id"] / key
        artifact.mkdir(parents=True)
        (artifact / "result.json").write_text("{}", encoding="utf-8")
        self.assertEqual(len(r._uncached(planned, after, self.out, set())), len(planned))

    def test_run_refuses_before_training_when_budget_is_short(self):
        # The pre-flight must raise at the top of run_research, before any
        # ledger row or model artifact is written.
        panel = pd.DataFrame([{"symbol": "000001", "date": pd.Timestamp("2026-10-26"),
                               "close": 10.0, "raw_open": 10.0}])
        ledger = self.out / "experiment_ledger.jsonl"
        rows = [{"event": "started", "key": f"old{i}"} for i in range(r.EXPERIMENT_LIMIT - 1)]
        ledger.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        with patch.object(r, "research_panel", return_value=(panel, {})), \
             patch.object(r, "data_quality", return_value={"issues": [], "execution_data_complete": True}), \
             patch.object(r, "build_features", side_effect=AssertionError("训练不应开始")):
            with self.assertRaises(RuntimeError) as raised:
                r.run_research({}, output_dir=self.out)
        self.assertIn("超出预算", str(raised.exception))
        remaining = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(remaining), r.EXPERIMENT_LIMIT - 1, "拒绝时不得写入新的 started 记录")


class FeeSettingTests(unittest.TestCase):
    """Both fee knobs must be readable from the table the user would edit."""

    def test_research_section_is_honoured_for_both(self):
        config = {"research": {"cost_bps": 2.5, "slippage_bps": 7.0}}
        args = r._portfolio_args(config, 10)
        self.assertAlmostEqual(args["cost_bps"], 2.5)
        self.assertAlmostEqual(args["slippage_bps"], 7.0)

    def test_top_level_still_works_for_older_configs(self):
        config = {"cost_bps": 3.0}
        self.assertAlmostEqual(r._portfolio_args(config, 10)["cost_bps"], 3.0)

    def test_research_section_wins_over_top_level(self):
        config = {"cost_bps": 99.0, "research": {"cost_bps": 2.5}}
        self.assertAlmostEqual(r._portfolio_args(config, 10)["cost_bps"], 2.5)

    def test_stress_tier_still_doubles_both(self):
        config = {"research": {"cost_bps": 2.5, "slippage_bps": 7.0}}
        args = r._portfolio_args(config, 10, stress=True)
        self.assertAlmostEqual(args["cost_bps"], 5.0)
        self.assertAlmostEqual(args["slippage_bps"], 14.0)

    def test_unset_fees_keep_the_documented_defaults(self):
        args = r._portfolio_args({}, 10)
        self.assertAlmostEqual(args["cost_bps"], 10.0)
        self.assertAlmostEqual(args["slippage_bps"], 5.0)


if __name__ == "__main__":
    unittest.main()
