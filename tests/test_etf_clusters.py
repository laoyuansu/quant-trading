"""``clusters`` must not silently drop funds when histories end on different days.

The bug this pins is quiet and destructive. ``clusters`` builds one column per
fund and then calls ``dropna(axis=1, how="any")``. A data refresh does not touch
every fund on the same run: on 2026-10-28 only 510300 and 513050 gained a bar.
Every other fund then had a NaN on that date and was deleted outright, so a
26-fund analysis came back claiming ``instruments: 2`` — and the stopping rule's
2.303 clusters turned into 1.465, which reads as "narrower than reported" rather
than "the alignment ate 24 funds".

Truncating to a common last session before aligning is the fix. Both behaviours
are pinned below: the old one so nobody reintroduces it, the new one so the
published number stays reproducible.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "regrade_etf_excess.py"


def _load_script(raw_dir: Path):
    """Import the script with its raw-data directory pointed at a temp folder."""
    spec = importlib.util.spec_from_file_location("regrade_etf_excess_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ETF_RAW_DIR = raw_dir
    return module


def _write_fund(folder: Path, symbol: str, sessions: int, extra_bar: bool = False,
                end: str = "2025-06-30") -> pd.Timestamp:
    """Write one fund's parquet, with an independent random walk per symbol.

    The window ends on ``end`` and runs backwards, so the fixture can be aligned
    with an artifact date instead of hoping a forward count from a fixed start
    happens to reach it.

    Returns the last common session, so callers can pass a real trading date to
    ``as_of`` instead of guessing one.
    """
    rng = np.random.default_rng(int(symbol) % 10_000)
    dates = pd.bdate_range(end=end, periods=sessions)
    if extra_bar:
        # The refresh that caused the bug *appended* a session, so the extra bar
        # has to extend the end. Building a longer range backwards from the same
        # ``end`` instead puts it at the start, where it cannot reproduce the
        # defect at all. Extending forwards also keeps the extra bar on a real
        # trading day; adding a calendar day would land on a weekend and break
        # the alignment for an unrelated reason.
        dates = pd.bdate_range(start=dates[0], periods=sessions + 1)
    close = 100 * np.cumprod(1 + rng.normal(0.0002, 0.012, len(dates)))
    pd.DataFrame({"date": dates, "close": close}).to_parquet(
        folder / f"{symbol}_daily.parquet", index=False)
    return dates[sessions - 1]


def test_one_fund_gaining_a_bar_does_not_delete_the_others():
    """The reported 2.303 -> 1.465 collapse, reproduced in miniature."""
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder)
        symbols = ["510300", "510500", "159901", "159903", "512170", "512690"]
        for symbol in symbols[:-1]:
            _write_fund(raw, symbol, 300)
        # A refresh touched only this last fund, exactly as happened for 510300.
        common_last = _write_fund(raw, symbols[-1], 300, extra_bar=True)
        module = _load_script(raw)

        untruncated = module.clusters(symbols)
        assert untruncated["instruments"] < len(symbols), (
            "the fixture must actually reproduce the drop, or this test proves nothing")

        truncated = module.clusters(symbols, as_of=common_last)
        assert truncated["instruments"] == len(symbols), (
            "truncating to a common session must keep every fund")


def test_truncation_is_what_makes_the_published_number_reproducible():
    """Same fund set, same data: only the as_of argument decides the answer."""
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder)
        symbols = [f"51{i:04d}" for i in range(6)]
        for symbol in symbols[:-1]:
            _write_fund(raw, symbol, 260)
        common_last = _write_fund(raw, symbols[-1], 260, extra_bar=True)
        module = _load_script(raw)

        before = module.clusters(symbols)
        after = module.clusters(symbols, as_of=common_last)
        assert before["instruments"] != after["instruments"], (
            "if both agree the argument is doing nothing")


def test_as_of_later_than_every_series_changes_nothing():
    """A cut-off past the data must not alter the result, only guard the alignment."""
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder)
        symbols = ["510300", "510500", "159901", "159903"]
        for symbol in symbols:
            _write_fund(raw, symbol, 240)
        module = _load_script(raw)

        assert module.clusters(symbols) == module.clusters(symbols, as_of="2099-01-01")


def _artifact(root: Path, symbol: str, last: pd.Timestamp, rows: int = 40) -> pd.Timestamp:
    """Write the minimum an experiment directory needs to be seen as an artifact.

    Returns the last *business* day at or before ``last``, since that is what
    actually lands in the file. Hardcoding the caller's requested date would let
    a weekend silently shift the expected cut-off by a day.
    """
    folder = root / "outputs" / "etf" / "pool" / symbol / "experiments" / "exp1" / "run1"
    folder.mkdir(parents=True)
    dates = pd.bdate_range(end=last, periods=rows)
    (folder / "result.json").write_text("{}", encoding="utf-8")
    pd.DataFrame({"date": dates, "net_return": 0.0,
                  "benchmark_net_return": 0.0}).to_csv(
        folder / "daily_returns.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"quarter": ["Q1"], "strategy": 0.0, "benchmark": 0.0}).to_csv(
        folder / "quarters.csv", index=False, encoding="utf-8-sig")
    return dates[-1]


def test_the_cut_off_comes_from_the_artifacts_not_from_the_newest_raw_bar():
    """A fresh raw bar must not move the analysis window.

    This is the defect that made the published cluster count unreproducible. The
    downloader appends a bar for whichever funds report first, so a rule of
    "align on whatever the raw files have" moves the window every refresh. The
    window has to be a fact about the stored record instead.
    """
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        # One artifact's run ends a session earlier than the other's; the
        # cut-off must be the minimum, i.e. the last session *every* run covers.
        _artifact(root, "510300", pd.Timestamp("2026-10-27"))
        earlier = _artifact(root, "510500", pd.Timestamp("2026-10-26"))

        raw = root / "raw"
        raw.mkdir()
        # Raw history has to *reach* the cut-off for both funds, or the
        # truncation leaves a series empty and the test passes vacuously.
        end = earlier.strftime("%Y-%m-%d")
        _write_fund(raw, "510500", 200, end=end)
        # A refresh touched only one fund, the way it touched 6 of 124 today:
        # it carries one bar *past* the cut-off, which is the whole problem.
        _write_fund(raw, "510300", 200, extra_bar=True, end=end)

        module = _load_script(raw)
        module.ROOT = root
        # ``artifacts()`` globs ``ROOT``; point it at the temp tree.
        original = module.artifacts
        module.artifacts = lambda: sorted(root.glob(
            "outputs/etf/pool/*/experiments/*/*"))

        cut_off = module.artifact_as_of()
        try:
            assert cut_off == earlier, (
                f"expected the earliest artifact end {earlier.date()}, got {cut_off}")
            untruncated = module.clusters(["510300", "510500"])
            assert untruncated["instruments"] == 1, (
                "the fixture must reproduce the refresh-induced drop: "
                f"got {untruncated}")
            assert module.clusters(["510300", "510500"],
                                   as_of=cut_off)["instruments"] == 2
        finally:
            module.artifacts = original


def test_the_null_universe_collapsing_is_an_error_not_a_numpy_leak():
    """The same refresh, one layer up: ``pool_verdict`` must say what went wrong.

    Untruncated, the null matrix keeps only the funds that reported today, so the
    universe drops below the number of passing instruments and ``rng.choice``
    raises "Cannot take a larger sample than population". That message names the
    symptom and hides the cause; the fixture below pins the explicit error.
    """
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        raw = root / "raw"
        raw.mkdir()
        symbols = ["510300", "510500", "159901"]
        end = "2026-10-27"
        for symbol in symbols[:-1]:
            _write_fund(raw, symbol, 60, end=end)
        # Only this one reports today; the other two stop the session before.
        _write_fund(raw, symbols[-1], 60, extra_bar=True, end=end)
        module = _load_script(raw)
        # No stored artifacts exist for this universe, so the cut-off has to come
        # from the rows themselves -- that is the untruncated path under test.
        module.artifacts = lambda: []

        rows = pd.DataFrame({
            "symbol": symbols,
            "strategy_sharpe_no_risk_free": [1.0] * 3,
            "corrected_compounded_excess": [0.1] * 3,
            "fold_count": [12] * 3,
            "rank_ic": [0.05] * 3,
        })
        with pytest.raises(RuntimeError, match="对齐后只剩"):
            module.pool_verdict(rows, draws=10)
