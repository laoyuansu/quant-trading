"""The daily routine must leave evidence that it ran, not just run.

The failure this guards against is not a crash — a crash is loud. It is the
quiet case: the script exits 0 having done nothing, the ledger stops growing,
and nobody notices for weeks because nothing anywhere says "no fill happened
today". Every stage therefore reports what it changed, including when the
answer is nothing.
"""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

import importlib.util

WORKSPACE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("daily_run", WORKSPACE / "scripts" / "daily_run.py")
daily_run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(daily_run)

#: The real paper ledger. Tests must leave every file here byte-identical.
REAL_LEDGER = WORKSPACE / "outputs" / "paper" / "execution"


def _ledger_fingerprint(ledger: Path | None = None) -> dict[str, str]:
    """Name → content hash for every file in the paper ledger directory.

    A file that appears between the two snapshots changes the key set, so a
    test that *creates* ``positions.csv`` trips the guard just as one that
    rewrites ``fills.csv`` does. Everything is kept, directories included, so
    no kind of change can slip past by not being hashed.
    """
    ledger = REAL_LEDGER if ledger is None else ledger
    if not ledger.exists():
        return {}
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "<dir>"
        for path in sorted(ledger.iterdir())
    }


class LedgerSafeTestCase(unittest.TestCase):
    """Base class that fails the test which touched the real paper ledger.

    On 2026-10-28 a test wrote ``fills.csv`` and ``positions.csv`` here. The
    values were correct, which is what made it dangerous: the run looked like
    pipeline output and would have been committed as such. Every test in this
    module therefore runs inside a before/after hash comparison, so the damage
    is attributed to the test that caused it instead of being noticed later —
    or not at all.
    """

    def setUp(self):
        self._ledger_before = _ledger_fingerprint()

    def tearDown(self):
        after = _ledger_fingerprint()
        if after == self._ledger_before:
            return
        changed = sorted(
            set(self._ledger_before) ^ set(after)
            | {name for name in set(after) & set(self._ledger_before)
               if self._ledger_before[name] != after[name]}
        )
        self.fail(f"测试改写了真实模拟盘台账：{changed}。所有 stage 都必须被 stub，"
                  f"或改写到临时目录。")


class LedgerStateTests(LedgerSafeTestCase):
    def test_missing_ledger_reports_zeros_not_an_error(self):
        """A first run has no ledger; that is a state, not a failure."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(daily_run, "ORDERS", root / "orders.csv"), \
                 patch.object(daily_run, "FILLS", root / "fills.csv"):
                self.assertEqual(daily_run._ledger_state(),
                                 {"orders": 0, "fills": 0, "settled": 0, "pending": 0})

    def test_settled_and_pending_are_counted_separately(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            fills = pd.DataFrame({
                "order_id": ["a", "b", "c"],
                "status": ["已回填", "已回填", "等待入场日行情"],
            })
            fills.to_csv(root / "fills.csv", index=False, encoding="utf-8-sig")
            with patch.object(daily_run, "ORDERS", root / "orders.csv"), \
                 patch.object(daily_run, "FILLS", root / "fills.csv"):
                state = daily_run._ledger_state()
            self.assertEqual(state["fills"], 3)
            self.assertEqual(state["settled"], 2)
            self.assertEqual(state["pending"], 1)


class StageReportTests(LedgerSafeTestCase):
    def test_settle_reports_zero_when_nothing_was_ready(self):
        """The "行情还没到" day must say so, not report silent success."""
        before = {"orders": 10, "fills": 10, "settled": 0, "pending": 10}
        after = dict(before)
        calls = []

        def fake_settle(config):
            calls.append(config)
            return pd.DataFrame()

        with patch.object(daily_run, "settle_orders", fake_settle), \
             patch.object(daily_run, "_ledger_state", side_effect=[before, after]):
            report = daily_run.step_settle({})
        self.assertEqual(calls, [{}])
        self.assertEqual(report["newly_settled"], 0)
        self.assertEqual(report["pending_after"], 10)

    def test_settle_reports_the_increment(self):
        before = {"orders": 10, "fills": 10, "settled": 0, "pending": 10}
        after = {"orders": 10, "fills": 10, "settled": 10, "pending": 0}
        with patch.object(daily_run, "settle_orders", lambda config: pd.DataFrame()), \
             patch.object(daily_run, "_ledger_state", side_effect=[before, after]):
            report = daily_run.step_settle({})
        self.assertEqual(report["newly_settled"], 10)
        self.assertEqual(report["pending_after"], 0)

    def test_orders_reports_whether_anything_was_recorded(self):
        """A non-rebalance day returns the existing plan and records nothing."""
        before = {"orders": 10, "fills": 10, "settled": 0, "pending": 10}
        existing = pd.DataFrame({"order_id": [f"o{i}" for i in range(10)]})
        with patch.object(daily_run, "record_orders", lambda config: existing), \
             patch.object(daily_run, "_ledger_state", side_effect=[before, dict(before)]):
            report = daily_run.step_orders({})
        self.assertFalse(report["recorded_now"])
        self.assertEqual(report["rows_returned"], 10)


class FailureRecordingTests(LedgerSafeTestCase):
    def test_a_failed_stage_is_written_with_the_error(self):
        clean = {"orders": 0, "fills": 0, "settled": 0, "pending": 0}
        with TemporaryDirectory() as folder:
            log = Path(folder) / "runs.jsonl"
            # Every stage is stubbed. Before the stages were isolated, patching
            # only ``fetch`` was enough because the first exception ended the
            # run; now a failure no longer short-circuits the next stage, so an
            # unstubbed one would reach the real ledgers and the network.
            with patch.object(daily_run, "RUN_LOG", log), \
                 patch.object(daily_run, "_load_config", lambda: {}), \
                 patch.object(daily_run, "_ledger_state", lambda: clean), \
                 patch.object(daily_run, "step_fetch", side_effect=RuntimeError("源站超时")), \
                 patch.object(daily_run, "step_settle", lambda config: {"newly_settled": 0}), \
                 patch.object(daily_run, "step_predict", lambda config: {"signal_date": "2026-10-27"}), \
                 patch.object(daily_run, "step_orders", lambda config: {"recorded_now": False}), \
                 patch.object(daily_run, "step_etf", lambda config: {"ok": 6, "failed": 0}), \
                 patch.object(daily_run, "step_etf_signal", lambda config: {}):
                code = daily_run.main()
            self.assertEqual(code, 1)
            record = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
            self.assertFalse(record["ok"])
            self.assertIn("源站超时", record["error"])
            self.assertEqual(record["failed_stages"], ["fetch"])

    def test_a_successful_run_appends_one_line_per_run(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "runs.jsonl"
            clean = {"orders": 0, "fills": 0, "settled": 0, "pending": 0}
            with patch.object(daily_run, "RUN_LOG", log), \
                 patch.object(daily_run, "_load_config", lambda: {}), \
                 patch.object(daily_run, "_ledger_state", lambda: clean), \
                 patch.object(daily_run, "step_fetch", lambda config: {"saved": 57, "failed": 0}), \
                 patch.object(daily_run, "step_predict", lambda config: {"signal_date": "2026-10-27"}), \
                 patch.object(daily_run, "step_settle", lambda config: {"newly_settled": 0}), \
                 patch.object(daily_run, "step_orders", lambda config: {"recorded_now": False}), \
                 patch.object(daily_run, "step_etf", lambda config: {"ok": 6, "failed": 0}), \
                 patch.object(daily_run, "step_etf_signal", lambda config: {}):
                self.assertEqual(daily_run.main(), 0)
                self.assertEqual(daily_run.main(), 0)
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            record = json.loads(lines[0])
            self.assertTrue(record["ok"])
            self.assertEqual(record["stages"]["fetch"]["saved"], 57)
            self.assertIn("started_at", record)
            self.assertIn("finished_at", record)


class NoRealLedgerWrites(unittest.TestCase):
    """The ledger guard must actually fire, not merely exist.

    They did, on 2026-10-28. Isolating the stages meant a failure in ``fetch``
    no longer ended the run, so a test that stubbed ``fetch`` and let the rest
    through reached ``settle_orders`` — which has no injected seam and wrote
    ``outputs/paper/execution/fills.csv`` and ``positions.csv`` with test
    timestamps. The values happened to be correct, which is exactly what makes
    this dangerous: a wrong test would have been noticed, a right one would
    have been committed as if the pipeline produced it.

    ``LedgerSafeTestCase`` is the repair. A guard nobody has seen fire is a
    guard nobody knows works, so this class points the fingerprint at a
    temporary directory and proves that both rewriting and creating a file are
    caught.
    """

    def test_a_rewrite_is_caught(self):
        with TemporaryDirectory() as folder:
            ledger = Path(folder)
            (ledger / "fills.csv").write_text("original", encoding="utf-8")
            before = _ledger_fingerprint(ledger)
            (ledger / "fills.csv").write_text("rewritten", encoding="utf-8")
            self.assertNotEqual(before, _ledger_fingerprint(ledger))

    def test_creating_a_new_ledger_file_is_caught(self):
        """``positions.csv`` did not exist before the incident; it was created."""
        with TemporaryDirectory() as folder:
            ledger = Path(folder)
            (ledger / "fills.csv").write_text("original", encoding="utf-8")
            before = _ledger_fingerprint(ledger)
            (ledger / "positions.csv").write_text("new", encoding="utf-8")
            self.assertNotEqual(before, _ledger_fingerprint(ledger))

    def test_an_untouched_ledger_matches(self):
        with TemporaryDirectory() as folder:
            ledger = Path(folder)
            (ledger / "fills.csv").write_text("original", encoding="utf-8")
            self.assertEqual(_ledger_fingerprint(ledger), _ledger_fingerprint(ledger))


class StageIsolationTests(LedgerSafeTestCase):
    """One stage's data gap must not starve the stages that do not share it.

    On 2026-10-28 a two-symbol download gap made ``predict`` refuse to build a
    cross-section, and because all five stages sat in one try block, ``settle``
    was skipped as well — the ledger stopped accumulating for a reason that had
    nothing to do with yesterday's fills. These tests pin the decoupling in both
    directions: settlement still runs when prediction fails, and ordering is
    still skipped when prediction fails because it would otherwise book stale
    names as if they were today's.
    """

    def _run(self, predict, settle, orders, etf_signal=None):
        folder = Path(self._tmp.name)
        log = folder / "runs.jsonl"
        with patch.object(daily_run, "RUN_LOG", log), \
             patch.object(daily_run, "_load_config", lambda: {}), \
             patch.object(daily_run, "_ledger_state",
                          lambda: {"orders": 0, "fills": 0, "settled": 0, "pending": 0}), \
             patch.object(daily_run, "step_fetch", lambda config: {"saved": 1}), \
             patch.object(daily_run, "step_predict", predict), \
             patch.object(daily_run, "step_settle", settle), \
             patch.object(daily_run, "step_orders", orders), \
             patch.object(daily_run, "step_etf", lambda config: {"ok": 6, "failed": 0}), \
             patch.object(daily_run, "step_etf_signal",
                          etf_signal or (lambda config: {})):
            code = daily_run.main()
        return code, json.loads(log.read_text(encoding="utf-8").splitlines()[-1])

    def setUp(self):
        self._tmp = TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_settlement_runs_even_when_prediction_refuses(self):
        def refuse(config):
            raise RuntimeError("最新交易日缺少 2 只证券的行情")
        code, record = self._run(refuse, lambda config: {"newly_settled": 3},
                                 lambda config: {"recorded_now": True})
        self.assertEqual(code, 1, "a failed stage must still fail the run")
        self.assertIn("error", record["stages"]["predict"])
        self.assertEqual(record["stages"]["settle"]["newly_settled"], 3)
        self.assertEqual(record["failed_stages"], ["predict"])

    def test_ordering_is_skipped_not_run_against_a_stale_candidate_file(self):
        def refuse(config):
            raise RuntimeError("最新交易日缺少 2 只证券的行情")
        called = []
        code, record = self._run(refuse, lambda config: {"newly_settled": 0},
                                 lambda config: called.append(True) or {"recorded_now": True})
        self.assertEqual(called, [], "orders must not run on a stale candidate list")
        self.assertFalse(record["stages"]["orders"].get("recorded_now", False))
        self.assertIn("skipped", record["stages"]["orders"])
        self.assertEqual(code, 1)

    def test_every_failed_stage_is_named_not_just_the_first(self):
        def refuse(config):
            raise RuntimeError("boom")
        code, record = self._run(refuse, refuse, lambda config: {"recorded_now": False})
        self.assertEqual(code, 1)
        self.assertEqual(sorted(record["failed_stages"]), ["predict", "settle"])
        # The first failure keeps the headline error; later ones must not erase it.
        self.assertIn("settle", record["error"], "the headline error is the first stage that failed")
        self.assertIn("predict", [e["stage"] for e in record["errors"]])

    def test_a_failing_fund_signal_does_not_erase_the_fund_download_report(self):
        """The two fund stages shared one try block, so one erased the other.

        ``step_etf`` downloads six funds and is the only evidence they are
        current; ``step_etf_signal`` then reads the archive. With one handler
        around both, a throw in the second replaced the first stage's report
        with its own error — the download succeeded and the record said nothing
        about it. That is the same coupling the stock stages were separated to
        remove, so it is pinned here as well.
        """
        def boom(config):
            raise RuntimeError("信号计算炸了")
        code, record = self._run(lambda config: {"signal_date": "2026-10-28"},
                                 lambda config: {"newly_settled": 0},
                                 lambda config: {"recorded_now": False},
                                 etf_signal=boom)
        self.assertEqual(record["stages"]["etf"]["ok"], 6,
                         "the successful download report must survive")
        self.assertIn("信号计算炸了", record["stages"]["etf_signal"]["error"])


class StaleSymbolTests(LedgerSafeTestCase):
    """A name that stopped updating looks healthy to a session-to-session check."""

    def _write(self, folder: Path, symbol: str, dates: list[str]):
        pd.DataFrame({"symbol": symbol, "date": pd.to_datetime(dates),
                      "close": 10.0}).to_parquet(folder / f"{symbol}_daily.parquet")

    def test_a_symbol_stuck_weeks_ago_is_reported(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self._write(root, "000001", ["2026-10-27"])
            self._write(root, "000002", ["2026-10-27"])
            # Ten business days behind: still has rows, so nothing looks missing.
            self._write(root, "000003", ["2026-10-13"])
            with patch.object(daily_run, "DEFAULT_RAW_DIR", root), \
                 patch.object(daily_run, "_delisted_symbols", lambda: set()):
                stale = daily_run._stale_symbols(["000001", "000002", "000003"])
            self.assertEqual([item["symbol"] for item in stale], ["000003"])
            self.assertGreater(stale[0]["lag_sessions"], 5)
            self.assertFalse(stale[0]["delisted"])

    def test_a_symbol_a_session_or_two_behind_is_left_to_the_coverage_check(self):
        """Two sessions is a subscription, not a stalled feed; don't cry wolf."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self._write(root, "000001", ["2026-10-27"])
            self._write(root, "000002", ["2026-10-23"])
            with patch.object(daily_run, "DEFAULT_RAW_DIR", root), \
                 patch.object(daily_run, "_delisted_symbols", lambda: set()):
                self.assertEqual(daily_run._stale_symbols(["000001", "000002"]), [])

    def test_delisted_names_are_marked_so_daily_noise_is_avoided(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self._write(root, "000001", ["2026-10-27"])
            self._write(root, "000024", ["2015-12-30"])
            with patch.object(daily_run, "DEFAULT_RAW_DIR", root), \
                 patch.object(daily_run, "_delisted_symbols", lambda: {"000024"}):
                stale = daily_run._stale_symbols(["000001", "000024"])
            self.assertEqual(len(stale), 1)
            self.assertTrue(stale[0]["delisted"])

    def test_current_symbols_are_not_reported(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for symbol in ("000001", "000002"):
                self._write(root, symbol, ["2026-10-27"])
            with patch.object(daily_run, "DEFAULT_RAW_DIR", root):
                self.assertEqual(daily_run._stale_symbols(["000001", "000002"]), [])

    def test_failed_request_with_current_file_is_not_called_stale(self):
        """A late failure does not un-download an earlier successful run.

        The three symbols that failed on 2026-10-28 had all carried the newest
        session already, so counting failures as staleness would have raised a
        false alarm every morning.
        """
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self._write(root, "000001", ["2026-10-27"])
            self._write(root, "000651", ["2026-10-27"])   # failed, but current
            with patch.object(daily_run, "DEFAULT_RAW_DIR", root):
                stale = daily_run._stale_symbols(["000001", "000651"])
            self.assertEqual(stale, [])


class CoverageGuardTests(LedgerSafeTestCase):
    def test_predict_refuses_a_partial_cross_section(self):
        """Half a download is a different strategy, so the run must stop."""
        panel = pd.DataFrame({
            "symbol": ["000001", "000002", "000001"],
            "date": pd.to_datetime(["2026-10-24", "2026-10-24", "2026-10-27"]),
            "close": [10.0, 20.0, 11.0],
        })
        config = {"research": {"universe": "configured"}, "symbols": ["000001", "000002"]}
        with patch.object(daily_run, "research_panel", lambda cfg: (panel, {})), \
             patch.object(daily_run, "generate_latest", lambda cfg: pd.DataFrame()):
            with self.assertRaises(RuntimeError) as caught:
                daily_run.step_predict(config)
        message = str(caught.exception)
        # The name that traded yesterday but has no bar today is the gap.
        self.assertIn("000002", message)
        # The name that does have a bar today must not be reported as missing.
        self.assertNotIn("000001", message)


if __name__ == "__main__":
    unittest.main()
