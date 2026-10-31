from __future__ import annotations

from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from quant_stock import research as r


class WorkflowIntegrationTests(unittest.TestCase):
    def test_three_model_families_train_predict_record_and_resume(self):
        # Synthetic price fixture checks plumbing, never strategy profitability.
        random = np.random.default_rng(42)
        dates = pd.bdate_range("2017-01-02", periods=1050)
        frames = []
        for n in range(8):
            price = 20 * np.exp(np.cumsum(random.normal(.0001, .01, len(dates))))
            opening = price * (1 + random.normal(0, .001, len(dates)))
            frames.append(pd.DataFrame({"symbol": f"{n+1:06}", "date": dates,
                "open": opening, "high": np.maximum(price, opening) * 1.01,
                "low": np.minimum(price, opening) * .99, "close": price,
                "volume": random.integers(100000, 1000000, len(dates)).astype(float),
                "raw_open": opening, "raw_close": price,
                "raw_preclose": np.r_[price[0], price[:-1]], "tradestatus": 1, "is_st": 0}))
        panel = pd.concat(frames, ignore_index=True)
        universe = {"selected_symbols": panel.symbol.unique().tolist(), "historical_snapshot_verified": True, "type": "synthetic_test_fixture", "as_of": str(dates[0].date())}
        clock = datetime.combine(dates[-1].date(), datetime.min.time()).replace(hour=18, tzinfo=r.SHANGHAI)
        with tempfile.TemporaryDirectory(dir=r.PROJECT_ROOT / ".tmp") as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            r.write_json(root / "data" / "universe.json", universe)
            output = root / "outputs" / "research"
            calendar = pd.bdate_range(dates[0], periods=1100)
            pd.DataFrame({"date": calendar, "is_trading_day": 1}).to_csv(root / "data" / "calendar.csv", index=False)
            config = {"start_date": str(dates[0].date()), "end_date": "today", "cost_bps": 10,
                      "research": {"evaluation_start": "20200101", "train_sessions": 504, "valid_sessions": 80}}
            with patch.object(r, "PROJECT_ROOT", root), patch.object(r, "load_panel", side_effect=lambda **kwargs: panel.copy()), patch.object(r, "now", return_value=clock):
                selected = ["momentum_h5", "ridge_h5", "lightgbm15_h5"]
                first = r.run_research(config, output, only=selected)
                self.assertEqual(first["completed_experiments"], 3)
                candidates = pd.read_csv(output / "latest_candidates.csv")
                self.assertEqual(len(candidates), 8)
                self.assertNotIn("next_return", candidates)
                self.assertNotIn("target", candidates)
                self.assertEqual(pd.Timestamp(candidates.signal_date.max()), dates[-1])
                self.assertTrue((output / "models").exists())
                models = list((output / "models").glob("*.joblib"))
                self.assertTrue(models)
                self.assertEqual(joblib.load(models[0]).horizon, 5)
                record = r.record_forecast(output, root / "paper")
                self.assertTrue(record.exists())
                candidate_bytes = (output / "latest_candidates.csv").read_bytes()
                checks = r.check_entries(config, output)
                self.assertEqual(len(checks), len(candidates))
                self.assertTrue(checks.entry_status.isin(["等待", "数据不足", "研究候选"]).all())
                self.assertEqual((output / "latest_candidates.csv").read_bytes(), candidate_bytes)
                self.assertTrue(list((root / "outputs" / "paper" / "entry_checks").glob("*.json")))
                replay = r.replay_forecasts(config, root / "paper")
                self.assertTrue(replay.status.str.contains("等待").all())
                ledger_before = (output / "experiment_ledger.jsonl").read_bytes()
                r.run_research(config, output, only=selected)
                self.assertEqual((output / "experiment_ledger.jsonl").read_bytes(), ledger_before)


if __name__ == "__main__":
    unittest.main()
