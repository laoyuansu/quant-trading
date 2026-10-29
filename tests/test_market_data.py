from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant_stock import market_data as market
from quant_stock.data import PROJECT_ROOT


def prices(value=10.0):
    dates = pd.date_range("2026-10-19", periods=3, freq="B")
    return pd.DataFrame({"date": dates, "symbol": "600000", "open": value, "high": value + 1,
                         "low": value - 1, "close": value, "volume": 1000,
                         "raw_open": value, "raw_close": value, "raw_preclose": value,
                         "tradestatus": 1, "is_st": 0})


class MarketDataTests(unittest.TestCase):
    def temp_root(self):
        return tempfile.TemporaryDirectory(dir=PROJECT_ROOT / ".tmp")

    def seed(self, root):
        path = root / "data" / "market_inventory" / "securities.csv"
        path.parent.mkdir(parents=True)
        pd.DataFrame([
            {"security_key": "SSE:600000", "exchange": "SSE", "symbol": "600000", "name": "Test",
             "ipo_date": "1999-01-01", "out_date": "", "source_status": "1", "board": "MAIN"},
            {"security_key": "SZSE:000024", "exchange": "SZSE", "symbol": "000024", "name": "Retired",
             "ipo_date": "1991-01-01", "out_date": "2015-12-31", "source_status": "0", "board": "MAIN"},
        ]).to_csv(path, index=False)

    def test_exchange_identity_routes_920_to_beijing_and_rejects_wrong_exchange(self):
        self.assertEqual(market.provider_code("BSE:920001"), "bj.920001")
        self.assertEqual(market.provider_code("SZSE:302132"), "sz.302132")
        with self.assertRaises(ValueError):
            market.provider_code("SSE:920001")
        with self.assertRaises(ValueError):
            market.provider_code("600000")
        with self.assertRaises(ValueError):
            market.provider_code("SSE:510300")

    def test_master_keeps_delisted_security_and_never_claims_complete_coverage(self):
        with self.temp_root() as folder:
            root = Path(folder)
            self.seed(root)
            report = market.build_master(root)
            frame = market.load_inventory(root)
            self.assertIn("SZSE:000024", set(frame.security_id))
            self.assertEqual(report["inventory_count"], 2)
            self.assertFalse(report["full_market_verified"])
            self.assertEqual(report["available_count"], 0)

    def test_incremental_checks_both_adjustment_and_raw_revisions(self):
        old, fresh = prices(), prices()
        fresh.loc[0, "close"] *= .9
        with self.assertRaisesRegex(ValueError, "full refresh"):
            market.merge_incremental(old, fresh)
        fresh = prices()
        fresh.loc[0, "raw_preclose"] = 8
        with self.assertRaisesRegex(ValueError, "full refresh"):
            market.merge_incremental(old, fresh)
        fresh = prices().iloc[1:].copy()
        combined = market.merge_incremental(old, fresh)
        self.assertEqual(len(combined), 3)
        self.assertFalse(combined.date.duplicated().any())

    def test_a_value_only_the_stored_file_knows_is_not_a_revision(self):
        """The first row of a fresh window has no predecessor, so its preclose is unknown.

        Sina derives ``raw_preclose`` from the previous close; on the window's
        first date there is none, while the stored BaoStock file has one. Treating
        that one-sided NaN as "changed" made every incremental run fall back to a
        full refresh of eleven years.
        """
        old, fresh = prices(), prices()
        fresh.loc[0, "raw_preclose"] = np.nan
        combined = market.merge_incremental(old, fresh)
        self.assertEqual(len(combined), 3)

    def test_an_overlap_where_nothing_is_comparable_is_still_a_failure(self):
        """Silence must not pass as agreement: no shared value is not the same as no change."""
        old, fresh = prices(), prices()
        fresh["raw_preclose"] = np.nan
        with self.assertRaisesRegex(ValueError, "no day known by both"):
            market.merge_incremental(old, fresh)

    def test_unknown_execution_state_is_retained_and_old_revision_is_recoverable(self):
        with self.temp_root() as folder:
            root = Path(folder)
            self.seed(root)
            market.build_master(root)
            old = market.save_bars(prices(), "SSE:600000", {"provider": "test"}, root)
            revised = prices(11)
            revised["is_st"] = np.nan
            new = market.save_bars(revised, "SSE:600000", {"provider": "revised"}, root)
            self.assertFalse(new["execution_fields_complete"])
            self.assertIn("is_st", new["missing_execution_fields"])
            archive = root / "data" / "market" / "revisions" / old["sha256"] / "SSE_600000.parquet"
            self.assertTrue(archive.exists())
            self.assertEqual(json.loads(archive.with_suffix(".json").read_text())["source"]["provider"], "test")
            report = market.write_coverage(root)
            self.assertEqual(report["available_count"], 1)
            self.assertEqual(report["execution_complete_count"], 0)
            self.assertEqual(report["securities"][0]["security_id"], "SSE:600000")

    def test_an_ex_dividend_date_leaves_history_incomplete_but_the_latest_row_usable(self):
        """The two completeness flags answer different questions and must not be merged.

        ``raw_preclose`` is blank on every ex-dividend date in every vendor:
        measured on 3203 BaoStock files, all 24009 ex-dates lacked it while all
        8,027,994 ordinary sessions had it. So whole-history completeness is
        unreachable by construction — it is the portfolio simulator's gate — and
        reading it as a coverage number reported 3 of 5482 securities when in
        fact 5217 could trade on the newest session.

        The security below is complete everywhere except its middle day, which is
        exactly the shape of a real dividend.
        """
        with self.temp_root() as folder:
            root = Path(folder)
            self.seed(root)
            market.build_master(root)
            frame = prices()
            frame.loc[1, "raw_preclose"] = np.nan          # ex-dividend day
            meta = market.save_bars(frame, "SSE:600000", {"provider": "test"}, root)
            self.assertFalse(meta["execution_fields_complete"],
                             "history with a blank ex-date must not claim completeness")
            self.assertEqual(meta["missing_execution_fields"], ["raw_preclose"])
            self.assertTrue(meta["execution_fields_complete_at_latest"],
                            "the newest session is intact, so a fresh candidate is executable")
            self.assertEqual(meta["missing_execution_fields_at_latest"], [])
            report = market.write_coverage(root)
            self.assertEqual(report["execution_complete_count"], 0)
            self.assertEqual(report["execution_complete_at_latest_count"], 1)

    def test_a_blank_newest_session_is_caught_by_the_latest_flag(self):
        """The complement: history complete, but nothing tradeable at the edge."""
        with self.temp_root() as folder:
            root = Path(folder)
            self.seed(root)
            market.build_master(root)
            frame = prices()
            frame.loc[2, "raw_open"] = np.nan             # newest session has no open
            meta = market.save_bars(frame, "SSE:600000", {"provider": "test"}, root)
            self.assertFalse(meta["execution_fields_complete"])
            self.assertFalse(meta["execution_fields_complete_at_latest"])
            self.assertEqual(meta["missing_execution_fields_at_latest"], ["raw_open"])

    def test_disk_guard_stops_before_any_provider_query(self):
        with self.temp_root() as folder:
            root = Path(folder)
            self.seed(root)
            market.build_master(root)
            with patch.object(market, "disk_guard", side_effect=OSError("disk floor")), patch.object(market, "_fetch_pair") as fetch:
                with self.assertRaisesRegex(OSError, "disk floor"):
                    market.fetch_market(root, max_symbols=1)
                fetch.assert_not_called()

    def test_legacy_hash_mismatch_does_not_enter_market_training_cache(self):
        with self.temp_root() as folder:
            root = Path(folder)
            self.seed(root)
            market.build_master(root)
            raw = root / "data" / "raw"
            raw.mkdir()
            prices().to_parquet(raw / "600000_daily.parquet")
            (root / "data" / "manifest.json").write_text(json.dumps({"files": {"600000": {"sha256": "wrong"}}}))
            report = market.import_legacy(root)
            self.assertEqual(report["available_count"], 0)
            self.assertFalse(market.security_path("SSE:600000", root).exists())

    def test_unsupported_symbols_do_not_consume_the_failure_budget(self):
        """A market the provider does not serve must not stop a run that can work.

        Measured before the fix: the queue was alphabetical by exchange, so all
        353 BSE names came first, BaoStock rejected three of them with 10004011,
        ``max_failures`` tripped, and the run completed **zero** symbols out of
        six — including the SSE and SZSE names behind them that would have
        worked.
        """
        with self.temp_root() as folder:
            root = Path(folder)
            path = root / "data" / "market_inventory" / "securities.csv"
            path.parent.mkdir(parents=True)
            pd.DataFrame([
                {"security_key": f"BSE:92000{i}", "exchange": "BSE", "symbol": f"92000{i}",
                 "name": "BSE", "ipo_date": "2020-01-01", "out_date": "",
                 "source_status": "not_reported", "board": "BSE"} for i in range(3)
            ] + [{"security_key": "SSE:600000", "exchange": "SSE", "symbol": "600000",
                  "name": "Served", "ipo_date": "1999-01-01", "out_date": "",
                  "source_status": "1", "board": "MAIN"}]).to_csv(path, index=False)
            market.build_master(root)

            def fake(security_id, start, end, provider, delay):
                if security_id.startswith("BSE:"):
                    raise RuntimeError("BaoStock query failed: 10004011 股票代码未标识sh或sz")
                return prices()

            with patch.object(market, "_fetch_pair", side_effect=fake), \
                 patch("baostock.login", return_value=SimpleNamespace(error_code="0", error_msg="")), \
                 patch("baostock.logout"):
                report = market.fetch_market(root, max_symbols=4, retries=0)
            run = report["last_fetch"]
            self.assertEqual(run["failed"], 0, "an unserved symbol was counted as a run failure")
            self.assertEqual(run["unsupported"], 3)
            self.assertEqual(run["completed"], 1, "the served symbol behind the BSE block never ran")

    def test_served_exchanges_are_queued_before_unserved_ones(self):
        """``max_symbols`` must not be spent on symbols that can never succeed."""
        with self.temp_root() as folder:
            root = Path(folder)
            path = root / "data" / "market_inventory" / "securities.csv"
            path.parent.mkdir(parents=True)
            rows = [{"security_key": f"BSE:92000{i}", "exchange": "BSE", "symbol": f"92000{i}",
                     "name": "BSE", "ipo_date": "2020-01-01", "out_date": "",
                     "source_status": "not_reported", "board": "BSE"} for i in range(5)]
            rows.append({"security_key": "SSE:600000", "exchange": "SSE", "symbol": "600000",
                         "name": "Served", "ipo_date": "1999-01-01", "out_date": "",
                         "source_status": "1", "board": "MAIN"})
            pd.DataFrame(rows).to_csv(path, index=False)
            market.build_master(root)
            report = market.fetch_market(root, dry_run=True, max_symbols=2)
            self.assertEqual(report["security_ids"], ["SSE:600000", "BSE:920000"], (
                "the batch budget was spent on BSE names ahead of an exchange that works"))

    def test_provider_restriction_stops_before_retry_or_next_security(self):
        with self.temp_root() as folder:
            root = Path(folder)
            self.seed(root)
            market.build_master(root)
            with patch.object(market, "_fetch_pair", side_effect=market.ProviderRestricted("HTTP 429")) as fetch:
                report = market.fetch_market(root, provider="eastmoney", max_symbols=2, retries=1)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(report["last_fetch"]["failed"], 1)
            self.assertIn("HTTP 429", report["last_fetch"]["source_error"])
            self.assertEqual(report["provider_failure_attempts_total"], 2)


if __name__ == "__main__":
    unittest.main()
