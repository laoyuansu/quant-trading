"""Offline tests for the two BaoStock fetch-stage defects.

Covers ``download_many``'s single retry after a dropped login and
``_baostock_code``'s Beijing-exchange (920xxx) routing. Every network call is
stubbed; nothing here touches baostock.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quant_stock import data


class _LoginResult:
    def __init__(self, error_code="0", error_msg="success"):
        self.error_code = error_code
        self.error_msg = error_msg


class DownloadManyRetryTests(unittest.TestCase):
    def setUp(self):
        task_tmp = data.PROJECT_ROOT / ".tmp"
        task_tmp.mkdir(exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=task_tmp)
        self.root = Path(self.directory.name)
        self.raw = self.root / "raw"

    def tearDown(self):
        self.directory.cleanup()

    def run_many(self, symbols, download, logins):
        """Call download_many with the SDK, sockets, sleeps and writes stubbed out."""
        output = io.StringIO()
        with patch.object(data.bs, "login", side_effect=logins) as login, \
             patch.object(data, "_close_baostock_session"), \
             patch.object(data, "_configure_socket_timeout"), \
             patch.object(data, "_download_daily_logged", side_effect=download) as fetch, \
             patch.object(data.time, "sleep"), \
             contextlib.redirect_stdout(output):
            paths, failures = data.download_many(symbols, "2024-01-01", "2024-01-05", output_dir=self.raw)
        return paths, failures, output.getvalue(), login, fetch

    def test_symbol_retried_once_after_re_login_success(self):
        calls = []

        def download(symbol, *args, **kwargs):
            calls.append(symbol)
            if symbol == "000060" and calls.count("000060") == 1:
                raise RuntimeError("BaoStock query failed: 10001001 用户未登录")
            return self.raw / f"{symbol}_daily.parquet"

        paths, failures, log, login, fetch = self.run_many(
            ["000060", "000061"], download, [_LoginResult(), _LoginResult()])
        self.assertEqual(failures, [])
        self.assertEqual([p.name for p in paths], ["000060_daily.parquet", "000061_daily.parquet"])
        self.assertEqual(login.call_count, 2)  # initial session + one re-login
        self.assertEqual([c.args[0] for c in fetch.call_args_list], ["000060", "000060", "000061"])
        self.assertIn("retried after re-login: saved 000060_daily.parquet", log)
        self.assertEqual(log.count("retried after re-login"), 1)
        self.assertIn("saved 000061_daily.parquet", log)
        # The first failure is still logged; it is only absent from the report.
        lines = log.splitlines()
        self.assertTrue(any(line.strip().startswith("failed:") for line in lines))
        self.assertFalse(any(line.strip().startswith("retry failed:") for line in lines))
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["failures"], [])
        self.assertEqual(manifest["last_fetch"]["success_count"], 2)

    def test_symbol_is_retried_only_once_and_then_recorded_as_failure(self):
        calls = []

        def download(symbol, *args, **kwargs):
            if symbol == "000060":
                calls.append(symbol)
                raise RuntimeError("BaoStock query failed: 10001001 用户未登录")
            return self.raw / f"{symbol}_daily.parquet"

        paths, failures, log, login, fetch = self.run_many(
            ["000060", "000061"], download, [_LoginResult(), _LoginResult()])
        self.assertEqual([p.name for p in paths], ["000061_daily.parquet"])
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0][0], "000060")
        self.assertIn("10001001", failures[0][1])
        self.assertIn("retry after re-login failed too", failures[0][1])
        self.assertEqual(calls, ["000060", "000060"])  # original + exactly one retry
        self.assertEqual(login.call_count, 2)
        self.assertNotIn("retried after re-login", log)
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([f["symbol"] for f in manifest["failures"]], ["000060"])

    def test_re_login_failure_breaks_and_keeps_recorded_failure(self):
        def download(symbol, *args, **kwargs):
            if symbol == "000061":
                raise RuntimeError("BaoStock query failed: 10001001 用户未登录")
            return self.raw / f"{symbol}_daily.parquet"

        paths, failures, log, login, fetch = self.run_many(
            ["000060", "000061", "000062"], download,
            [_LoginResult(), _LoginResult("10001001", "用户未登录")])
        self.assertEqual([p.name for p in paths], ["000060_daily.parquet"])
        self.assertEqual([s for s, _ in failures], ["000061"])
        self.assertIn("10001001", failures[0][1])
        self.assertEqual(login.call_count, 2)
        self.assertEqual([c.args[0] for c in fetch.call_args_list], ["000060", "000061"])
        self.assertNotIn("000062", log)  # the loop stopped; no retry without a live session
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([f["symbol"] for f in manifest["failures"]], ["000061"])
        self.assertIn("000061", log)

    def test_re_login_failure_raises_when_no_symbol_succeeded(self):
        def download(symbol, *args, **kwargs):
            raise RuntimeError("BaoStock query failed: 10001001 用户未登录")

        with self.assertRaisesRegex(RuntimeError, "No data downloaded"):
            self.run_many(["000060"], download, [_LoginResult(), _LoginResult("1", "boom")])
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([f["symbol"] for f in manifest["failures"]], ["000060"])

    def test_symbol_that_succeeds_first_time_is_never_retried(self):
        def download(symbol, *args, **kwargs):
            return self.raw / f"{symbol}_daily.parquet"

        paths, failures, log, login, fetch = self.run_many(
            ["000060", "000061"], download, [_LoginResult()])
        self.assertEqual(len(paths), 2)
        self.assertEqual(failures, [])
        self.assertEqual(login.call_count, 1)
        self.assertEqual(fetch.call_count, 2)
        self.assertNotIn("retried after re-login", log)


class BaostockCodeRoutingTests(unittest.TestCase):
    def test_beijing_920_family_is_refused_instead_of_sent_to_shanghai(self):
        with self.assertRaises(NotImplementedError) as raised:
            data._baostock_code("920001")
        message = str(raised.exception)
        self.assertIn("920001", message)
        self.assertIn("北交所", message)
        self.assertIn("baostock 不支持", message)

    def test_shanghai_b_share_900_stays_on_shanghai(self):
        self.assertEqual(data._baostock_code("900901"), "sh.900901")

    def test_beijing_8_prefix_keeps_its_bj_prefix(self):
        self.assertEqual(data._baostock_code("830799"), "bj.830799")

    def test_existing_exchange_rules_are_unchanged(self):
        self.assertEqual(data._baostock_code("600000"), "sh.600000")
        self.assertEqual(data._baostock_code("510300"), "sh.510300")
        self.assertEqual(data._baostock_code("000001"), "sz.000001")
        self.assertEqual(data._baostock_code("300750"), "sz.300750")
        self.assertEqual(data._baostock_code("430047"), "bj.430047")
        with self.assertRaises(ValueError):
            data._baostock_code("700001")


if __name__ == "__main__":
    unittest.main()
