from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from quant_stock.market_training import listing_filter, prepare_samples, split_before, horizon_frame, run_training
import json


class MarketTrainingTests(unittest.TestCase):
    def test_listing_dates_apply_even_if_current_status_is_delisted(self):
        rows = pd.DataFrame({"date": pd.to_datetime(["2019-01-01", "2020-01-01", "2021-01-01"])})
        filtered = listing_filter(rows, {"ipo_date": "2019-06-01", "out_date": "2021-01-01", "status": "0"})
        self.assertEqual(filtered.date.tolist(), [pd.Timestamp("2020-01-01")])
        with self.assertRaises(ValueError):
            listing_filter(rows, {"ipo_date": ""})

    def test_labels_are_purged_on_both_boundaries(self):
        dates = pd.bdate_range("2020-01-01", periods=90)
        data = pd.DataFrame({"date": dates, "label_end_date": pd.Series(dates).shift(-11), "target": 1.0})
        settings = {"valid_sessions": 20, "train_sessions": 30, "min_train_sessions": 20}
        training, valid = split_before(data, dates, dates[80], settings)
        self.assertLess(training.label_end_date.max(), valid.date.min())
        self.assertLess(valid.label_end_date.max(), dates[80])
        self.assertTrue((training.date >= dates[30]).all())

    def test_partition_targets_are_cross_sectional_and_latest_has_no_label(self):
        dates = pd.bdate_range("2020-01-01", periods=500)
        settings = {"train_sessions": 60, "valid_sessions": 40, "evaluation_quarters": 1,
                    "horizons": [5, 10, 20], "min_train_sessions": 50, "max_prepared_gib": 1}
        with tempfile.TemporaryDirectory(dir=Path(__file__).parents[1] / ".tmp") as directory:
            root = Path(directory)
            (root / "data/market/bars").mkdir(parents=True)
            pd.DataFrame({"date": dates, "is_trading_day": 1}).to_csv(root / "data/calendar.csv", index=False)
            metadata, partitions = [], []
            for number, rate in enumerate([0.001, 0.003]):
                sid = ["SSE:600001", "SZSE:000001"][number]
                values = 10 * np.exp(np.arange(len(dates)) * rate)
                frame = pd.DataFrame({"date": dates, "open": values, "high": values * 1.02,
                                      "low": values * .98, "close": values * 1.005,
                                      "volume": 1e6 + np.arange(len(dates)), "tradestatus": 1})
                path = root / "data/market/bars" / f"test{number}.parquet"
                frame.to_parquet(path, index=False)
                partitions.append({"security_id": sid, "path": str(path)})
                metadata.append({"security_id": sid, "ipo_date": "2010-01-01", "out_date": "", "name": sid})
            pd.DataFrame(metadata).to_csv(root / "data/market/securities.csv", index=False)
            prepared, _, report = prepare_samples(root, {"securities": partitions}, settings, dates[-1])
            frame = horizon_frame(prepared, 5)
            mature = frame.dropna(subset=["target"])
            self.assertGreater(mature.target.abs().max(), 0.001)
            self.assertLess(mature.groupby("date").target.mean().abs().max(), 1e-7)
            self.assertTrue(frame.loc[frame.date == dates[-1], "target"].isna().all())
            self.assertEqual(report["feature_ready_securities"], 2)
            self.assertEqual(set(frame.symbol.astype(str)), {"SSE:600001", "SZSE:000001"})

    def test_actual_fit_cache_models_and_global_budget_preserve_prior_trials(self):
        dates = pd.bdate_range("2018-01-01", periods=1400)
        settings = {"train_sessions": 60, "valid_sessions": 40, "evaluation_quarters": 4,
                    "horizons": [5], "min_train_sessions": 50, "max_prepared_gib": 1,
                    "params": {"num_leaves": 7, "max_depth": 4, "n_estimators": 20,
                               "min_child_samples": 10, "n_jobs": 1}}
        with tempfile.TemporaryDirectory(dir=Path(__file__).parents[1] / ".tmp") as directory:
            root = Path(directory)
            bars_root = root / "data/market/bars"
            bars_root.mkdir(parents=True)
            (root / "outputs/market").mkdir(parents=True)
            pd.DataFrame({"date": dates, "is_trading_day": 1}).to_csv(root / "data/calendar.csv", index=False)
            metadata, partitions = [], []
            for number in range(6):
                sid = f"SSE:{600001+number}"
                t = np.arange(len(dates))
                values = 10 * np.exp(t * .0001 + .04 * np.sin(t / (9 + number)))
                frame = pd.DataFrame({"date": dates, "open": values, "high": values * 1.02,
                                      "low": values * .98, "close": values * (1 + .002*np.cos(t / 8)),
                                      "volume": 1e6 + 3000*np.sin(t / 12), "tradestatus": 1})
                path = bars_root / f"SSE_{600001+number}.parquet"
                frame.to_parquet(path, index=False)
                partitions.append({"security_id": sid, "path": str(path)})
                metadata.append({"security_id": sid, "ipo_date": "2010-01-01", "out_date": "", "name": sid})
            pd.DataFrame(metadata).to_csv(root / "data/market/securities.csv", index=False)
            (root / "outputs/market/coverage.json").write_text(json.dumps(
                {"as_of": str(dates[-1].date()), "securities": partitions, "inventory_count": 6,
                 "available_count": 6, "full_market_verified": False}), encoding="utf-8")
            for filename in ("pyproject.toml", "requirements-lock.txt"):
                (root / filename).write_text("test fixture", encoding="utf-8")
            ledger = root / "outputs/research/experiment_ledger.jsonl"
            ledger.parent.mkdir(parents=True)
            old_record = json.dumps({"event": "started", "key": "preserved-old-trial"}) + "\n"
            ledger.write_text(old_record, encoding="utf-8")
            first = run_training(root, settings)
            second = run_training(root, settings)
            self.assertEqual(first["data_fingerprint"], second["data_fingerprint"])
            self.assertEqual(first["research_gate"], "insufficient_data")
            self.assertEqual(first["horizons"]["5"]["fitted_scope"]["train_securities"], 6)
            attempts = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sum(item["event"] == "started" for item in attempts), 2)
            self.assertTrue(ledger.read_text(encoding="utf-8").startswith(old_record))
            latest = pd.read_csv(root / "outputs/market/training/latest_predictions.csv")
            self.assertEqual(len(latest), 6)
            self.assertFalse({"target", "next_return", "label_end_date"} & set(latest.columns))
            self.assertTrue(latest.status.eq("研究观察").all())


if __name__ == "__main__":
    unittest.main()
