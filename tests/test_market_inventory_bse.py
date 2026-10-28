"""BSE branch of the security inventory: recognition, merge safety, idempotency.

These tests pin one property above all others: adding BSE rows must never shrink
or rewrite the SSE/SZSE part of the table, and a run without a captured BSE
source must say so instead of reporting an exchange with zero securities.
"""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_market_inventory.py"
spec = importlib.util.spec_from_file_location("prepare_market_inventory_bse", SCRIPT)
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)

LISTING_COLUMNS = ["证券代码", "证券简称", "总股本", "流通股本", "上市日期", "所属行业", "地区", "报告日期"]


def listing_frame(rows=None):
    rows = rows or [["920001", "纬达光电", 153646104, 90052514, "2022-12-27", "电子", "广东省", "2026-10-28"],
                    ["920002", "万达轴承", 63704155, 44597153, "2024-05-30", "通用设备", "江苏省", "2026-10-28"],
                    ["830799", "艾融软件", 107649300, 107649300, "2020-07-27", "软件", "上海市", "2026-10-28"]]
    return pd.DataFrame(rows, columns=LISTING_COLUMNS)


def write_bse_snapshot(destination: Path, frame: pd.DataFrame) -> Path:
    """Write a content-addressed BSE snapshot exactly as the refresh branch does."""
    payload = frame.to_csv(index=False).encode("utf-8-sig")
    digest = hashlib.sha256(payload).hexdigest()
    path = destination / "sources" / f"bse_stock_info_{digest}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def exchange_entry(report: dict, exchange: str) -> dict:
    return next(item for item in report["exchanges"] if item["exchange"] == exchange)


def baostock_master() -> pd.DataFrame:
    return pd.DataFrame([
        ["sh.600000", "浦发银行", "1999-11-10", "", "1", "1"],
        ["sh.600001", "邯郸钢铁", "1998-01-22", "2009-12-29", "1", "0"],
        ["sz.000001", "平安银行", "1991-04-03", "", "1", "1"],
        ["sh.510300", "沪深300ETF", "2012-05-28", "", "5", "1"],
    ], columns=["code", "code_name", "ipoDate", "outDate", "type", "status"])


class BseClassificationTests(unittest.TestCase):
    def test_bse_code_families_are_recognized_only_when_qualified(self):
        for symbol in ("920001", "430047", "830799", "871981", "873169"):
            self.assertEqual(inventory.classify_security(f"bj.{symbol}", "1"), ("BSE", "BSE"), symbol)
        # The BSE endpoint returns bare six-digit codes; bare digits are not a market claim.
        for code in ("920001", "430047", "830799", "873169"):
            self.assertIsNone(inventory.classify_security(code, "1"), code)
        self.assertIsNone(inventory.classify_security("sh.920001", "1"))
        self.assertIsNone(inventory.classify_security("sz.920001", "1"))
        self.assertIsNone(inventory.classify_security("bj.600000", "1"))
        self.assertIsNone(inventory.classify_security("bj.920001", "2"))

    def test_bare_source_codes_are_qualified_by_the_endpoint_not_by_digits(self):
        self.assertEqual(inventory.qualify_bse_symbol("920001"), "bj.920001")
        self.assertEqual(inventory.qualify_bse_symbol(" 920001 "), "bj.920001")
        self.assertEqual(inventory.qualify_bse_symbol("920001.0"), "bj.920001")
        self.assertEqual(inventory.qualify_bse_symbol(830799), "bj.830799")
        self.assertIsNone(inventory.qualify_bse_symbol(""))
        self.assertIsNone(inventory.qualify_bse_symbol("abcdef"))
        self.assertIsNone(inventory.qualify_bse_symbol("92000.1"))
        self.assertIsNone(inventory.qualify_bse_symbol("9200011"))


class BseRowTests(unittest.TestCase):
    def test_rows_are_namespaced_and_leave_status_unreported_rather_than_guessed(self):
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            rows, rejected = inventory.prepare_bse_inventory(listing_frame(), "2026-10-28", Path(folder))
        self.assertTrue(rejected.empty)
        self.assertEqual(rows.security_key.tolist(), ["BSE:830799", "BSE:920001", "BSE:920002"])
        self.assertEqual(rows.provider_code.tolist(), ["bj.830799", "bj.920001", "bj.920002"])
        self.assertTrue(rows.exchange.eq("BSE").all())
        self.assertTrue(rows.board.eq("BSE").all())
        self.assertTrue(rows.source_type.eq("1").all())
        # The listing carries no delisting status; an unknown must not become "1".
        self.assertTrue(rows.source_status.eq("not_reported").all())
        self.assertTrue(rows.out_date.eq("").all())
        self.assertTrue(rows.listing_interval_state.eq("within_reported_interval_status_unreported").all())
        self.assertFalse(rows.historical_code_mapping_verified.any())

    def test_future_listing_date_is_not_called_current(self):
        frame = listing_frame([["920100", "未上市", 1, 1, "2030-01-01", "x", "x", "2026-10-28"]])
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            rows, _ = inventory.prepare_bse_inventory(frame, "2026-10-28", Path(folder))
        self.assertEqual(rows.listing_interval_state.iloc[0], "not_yet_listed")

    def test_duplicate_codes_in_one_response_stop_the_run(self):
        frame = pd.concat([listing_frame(), listing_frame().iloc[[0]]], ignore_index=True)
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            with self.assertRaises(ValueError):
                inventory.prepare_bse_inventory(frame, "2026-10-28", Path(folder))


class MergeTests(unittest.TestCase):
    def test_merging_bse_rows_keeps_every_existing_sse_szse_row(self):
        root = SCRIPT.parents[1]
        roster, _ = inventory.prepare_inventory(baostock_master(), "2026-10-28", root)
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            bse, _ = inventory.prepare_bse_inventory(listing_frame(), "2026-10-28", Path(folder))
        prior = pd.concat([roster, pd.DataFrame([{
            "security_key": "SZSE:302132", "provider_code": "sz.302132", "exchange": "SZSE", "symbol": "302132",
            "board": "CHINEXT", "name": "中航成飞", "ipo_date": "2010-08-27", "out_date": "",
            "source_type": "1", "source_status": "1", "as_of": "2026-10-27",
            "listing_interval_state": "within_reported_listing_interval",
            "local_daily_file_present": "False", "historical_code_mapping_verified": "False"}])], ignore_index=True)
        merged, stats = inventory.merge_inventory(prior, roster, bse)
        self.assertEqual(int(merged.exchange.eq("SSE").sum()), 2)
        # A row in the prior table but outside the current roster survives untouched.
        self.assertEqual(int(merged.exchange.eq("SZSE").sum()), 2)
        self.assertIn("SZSE:302132", set(merged.security_key))
        self.assertEqual(int(merged.exchange.eq("BSE").sum()), 3)
        self.assertEqual(merged.security_key.duplicated().sum(), 0)
        self.assertEqual(stats["retained_prior_rows_not_in_current_source"], 1)
        self.assertEqual(stats["retained_prior_keys"], ["SZSE:302132"])
        self.assertEqual(stats["bse_rows_added"], 3)

    def test_merge_is_idempotent_and_never_renumbers_bse_into_another_namespace(self):
        root = SCRIPT.parents[1]
        roster, _ = inventory.prepare_inventory(baostock_master(), "2026-10-28", root)
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            bse, _ = inventory.prepare_bse_inventory(listing_frame(), "2026-10-28", Path(folder))
        once, _ = inventory.merge_inventory(None, roster, bse)
        twice, stats = inventory.merge_inventory(once, roster, bse)
        pd.testing.assert_frame_equal(once, twice)
        self.assertEqual(stats["bse_rows_added"], 0)
        self.assertEqual(stats["bse_rows_refreshed"], 3)
        self.assertTrue(once.loc[once.exchange.eq("BSE"), "security_key"].str.startswith("BSE:").all())


class RunTests(unittest.TestCase):
    def make_root(self, folder: str) -> Path:
        root = Path(folder)
        (root / "data").mkdir(parents=True)
        baostock_master().to_csv(root / "data" / "stock_basic.csv", index=False, encoding="utf-8")
        return root

    def test_bse_rows_join_the_table_and_sse_szse_rows_are_unchanged(self):
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            root = self.make_root(folder)
            destination = root / "data" / "market_inventory"
            inventory.run(root, as_of="2026-10-28")
            baseline = pd.read_csv(destination / "securities.csv", dtype=str).fillna("")
            first = exchange_entry(inventory.run(root, as_of="2026-10-28"), "BSE")
            self.assertFalse(first["source_captured"])
            self.assertEqual(first["candidate_securities"], 0)

            write_bse_snapshot(destination, listing_frame())
            second = inventory.run(root, as_of="2026-10-28")
            merged = pd.read_csv(destination / "securities.csv", dtype=str).fillna("")
            for exchange in ("SSE", "SZSE"):
                before = baseline.loc[baseline.exchange.eq(exchange)].sort_values("security_key").reset_index(drop=True)
                after = merged.loc[merged.exchange.eq(exchange)].sort_values("security_key").reset_index(drop=True)
                pd.testing.assert_frame_equal(before, after)
            self.assertEqual(int(merged.exchange.eq("BSE").sum()), 3)
            bse = exchange_entry(second, "BSE")
            self.assertEqual(bse["candidate_securities"], 3)
            self.assertTrue(bse["source_captured"])
            self.assertFalse(bse["source_status_reported_by_provider"])
            self.assertFalse(second["complete_all_a_coverage_verified"])

    def test_rerun_after_bse_merge_is_byte_identical(self):
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            root = self.make_root(folder)
            destination = root / "data" / "market_inventory"
            write_bse_snapshot(destination, listing_frame())
            inventory.run(root, as_of="2026-10-28")
            path = destination / "securities.csv"
            first = path.read_bytes()
            inventory.run(root, as_of="2026-10-28")
            self.assertEqual(path.read_bytes(), first)
            # A no-op re-run replaced nothing, so it must not file a "previous"
            # snapshot. Archiving unconditionally leaves a copy byte-identical to
            # the live table, which later reads as evidence of a change that
            # never happened.
            identifier = hashlib.sha256(first).hexdigest()
            self.assertFalse((destination / "snapshots" / "metadata" / identifier / "securities.csv").exists(),
                             "内容未变的重跑不得归档一份与现表相同的历史快照")

    def test_a_real_change_archives_the_table_it_replaces(self):
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            root = self.make_root(folder)
            destination = root / "data" / "market_inventory"
            first_report = inventory.run(root, as_of="2026-10-28")
            path = destination / "securities.csv"
            before = path.read_bytes()
            # Adding the BSE source changes the merged table.
            write_bse_snapshot(destination, listing_frame())
            second_report = inventory.run(root, as_of="2026-10-28")
            self.assertNotEqual(path.read_bytes(), before)
            archived = destination / "snapshots" / "metadata" / hashlib.sha256(before).hexdigest() / "securities.csv"
            self.assertTrue(archived.is_file(), "被替换的旧表必须按内容哈希归档")
            self.assertEqual(archived.read_bytes(), before)
            # The report must name the archive it actually wrote.
            self.assertEqual(second_report["merge"]["previous_securities_archived_to"], str(archived))
            self.assertIsNone(first_report["merge"]["previous_securities_archived_to"],
                              "第一次运行没有可归档的旧表")

    def test_missing_cached_snapshot_is_reported_as_not_captured(self):
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            root = self.make_root(folder)
            report = inventory.run(root, as_of="2026-10-28")
            self.assertEqual(report["bse_source"]["status"], "not_captured")
            self.assertIsNone(report["bse_source"]["snapshot"])
            self.assertIn("不进入任何训练候选", " ".join(report["limitations"]))

    def test_tampered_snapshot_is_ignored(self):
        with tempfile.TemporaryDirectory(dir=SCRIPT.parents[1] / ".tmp") as folder:
            root = self.make_root(folder)
            destination = root / "data" / "market_inventory"
            path = write_bse_snapshot(destination, listing_frame())
            path.write_bytes(path.read_bytes() + b"tampered\n")
            report = inventory.run(root, as_of="2026-10-28")
            self.assertFalse(report["exchanges"][2]["source_captured"])
            self.assertEqual(report["exchanges"][2]["candidate_securities"], 0)


if __name__ == "__main__":
    unittest.main()
