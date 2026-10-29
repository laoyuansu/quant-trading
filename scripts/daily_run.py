"""One trading day's research routine, recorded so a silent run is detectable.

The routine itself is short — fetch, predict, then settle yesterday's orders or
record today's, depending on whether the rebalance cadence says so. What makes
this worth a script rather than a shell one-liner is the record it leaves.

A command that succeeds silently and a command that silently did nothing look
identical from the outside. `fetch` printed nothing on this machine for two runs
before anyone noticed it had actually worked; the reverse — printing nothing
because it did nothing — would have gone unnoticed for weeks, and the paper
ledger would simply have stopped accumulating without any signal. So every run
appends one JSON line saying what each stage did, and a stage that changes
nothing says so explicitly.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import traceback

import pandas as pd
import tomllib

from quant_stock.data import DEFAULT_RAW_DIR, PROJECT_ROOT, download_many
from quant_stock.paper import ORDERS, FILLS, record_orders, settle_orders
from quant_stock.research import generate_latest, get_universe, now, research_panel

CONFIG_PATH = PROJECT_ROOT / "config.toml"
RUN_LOG = PROJECT_ROOT / "outputs" / "paper" / "daily_runs.jsonl"


def _load_config() -> dict:
    with CONFIG_PATH.open("rb") as stream:
        return tomllib.load(stream)


def _panel_latest(panel: pd.DataFrame) -> str:
    return str(pd.Timestamp(panel["date"].max()).date())


def _ledger_state() -> dict:
    """Counts that make "nothing changed" distinguishable from "did not run"."""
    state = {"orders": 0, "fills": 0, "settled": 0, "pending": 0}
    if ORDERS.exists():
        orders = pd.read_csv(ORDERS, dtype={"symbol": str})
        state["orders"] = int(len(orders))
    if FILLS.exists():
        fills = pd.read_csv(FILLS, dtype={"symbol": str})
        state["fills"] = int(len(fills))
        if "status" in fills:
            settled = fills["status"].astype(str).str.contains("已回填", na=False)
            state["settled"] = int(settled.sum())
            state["pending"] = int((~settled).sum())
    return state


def step_fetch(config: dict) -> dict:
    """Download, then report which symbols are *actually* stale.

    A failed request is not the same as stale data: the write happens after the
    request, so a symbol can fail on the last page and still carry the newest
    session from an earlier run. What matters for the pipeline is not how many
    requests failed but whether every inactive symbol has a bar for the newest
    session — that is the condition the cross-section needs, and it is measured
    from the files rather than inferred from the failure list.

    ``incremental=True`` asks each symbol only for what it is missing, starting
    at its own last stored session. The full-history request was the single
    largest cost in the daily run (~51 min for 66 symbols, see
    ``reports/PHASE2_32_RESOURCE_MEASUREMENT.md``); this makes a normal day a
    few seconds per symbol instead.

    It is safe because of two things measured rather than assumed. The provider's
    adjusted series is stable between corporate actions, so an appended fragment
    lines up with what is stored. And when that is *not* true — a split or a
    dividend re-bases the whole history onto the new price — the overlap row
    exposes it and ``data`` falls back to a full re-download of that symbol, so
    a corporate action costs one symbol its full history, not the run its speed.
    """
    symbols, _ = get_universe(config)
    paths, failures = download_many(
        symbols=symbols,
        start_date=str(config.get("start_date", "20150101")),
        end_date=str(config.get("end_date", "today")),
        adjust=str(config.get("adjust", "qfq")),
        provider=str(config.get("provider", "baostock")),
        output_dir=DEFAULT_RAW_DIR,
        incremental=True,
    )
    stale = _stale_symbols(symbols)
    # Split what needs attention from what is simply finished. Only the first
    # list reaches the run summary; both stay in the record.
    live_stale = [item for item in stale if not item["delisted"]]
    return {"saved": len(paths), "failed": len(failures),
            "failed_symbols": [str(item[0]) for item in failures[:10]],
            "failure_reasons": {str(item[0]): str(item[1])[:80] for item in failures[:10]},
            "stale": stale, "stale_count": len(stale),
            "stale_live": live_stale, "stale_live_count": len(live_stale)}


#: How far behind the cohort a symbol must fall before it is called stale. A
#: single missing session is already caught by the cross-section coverage check
#: in ``step_predict``; this window is for the case that check cannot see — a
#: name that stopped updating weeks ago and therefore looks self-consistent.
STALE_SESSIONS = 5


def _delisted_symbols() -> set[str]:
    """Symbols the market inventory records as having ended their listing.

    The inventory report names its outputs as file paths, so the listing state
    has to be read from the securities table rather than from the report's own
    JSON — an earlier version looked for a list where a path was stored and
    silently returned an empty set, which made every delisted name look like a
    stalled feed.
    """
    report_path = PROJECT_ROOT / "reports" / "MARKET_INVENTORY.json"
    if not report_path.exists():
        return set()
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return set()
    outputs = report.get("outputs") or {}
    table = outputs.get("securities")
    if isinstance(table, str):
        table = PROJECT_ROOT / "data" / "market_inventory" / "securities.csv"
        if not Path(table).exists():
            return set()
    else:
        return set()
    try:
        frame = pd.read_csv(table, dtype=str)
    except (OSError, pd.errors.ParserError):
        return set()
    if "listing_interval_state" not in frame:
        return set()
    ended = frame.loc[frame["listing_interval_state"].astype(str).str.contains("delisted", na=False)]
    return {str(code).split(".")[-1].zfill(6) for code in ended.get("symbol", [])}


def _stale_symbols(symbols: list[str]) -> list[dict]:
    """Symbols whose newest bar predates the cohort's newest session.

    Delisted names are expected to stop and are excluded: reporting them every
    morning would bury the one line that matters. What remains is split by
    ``lag_sessions`` — a name one or two sessions behind is caught by the
    coverage check inside ``step_predict`` anyway, while a name weeks behind
    passes that check because it is consistent with itself.
    """
    paths = {path.stem.replace("_daily", ""): path
             for path in DEFAULT_RAW_DIR.glob("*_daily.parquet")}
    newest_by_symbol: dict[str, pd.Timestamp] = {}
    for symbol in symbols:
        path = paths.get(str(symbol).zfill(6))
        if path is None:
            continue
        dates = pd.to_datetime(pd.read_parquet(path, columns=["date"])["date"], errors="coerce")
        if len(dates):
            newest_by_symbol[str(symbol).zfill(6)] = dates.max()
    if not newest_by_symbol:
        return []
    cohort_latest = max(newest_by_symbol.values())
    ended = _delisted_symbols()
    stale = []
    for symbol, newest in sorted(newest_by_symbol.items()):
        if newest >= cohort_latest:
            continue
        lag = int(len(pd.bdate_range(newest, cohort_latest)) - 1)
        if lag < STALE_SESSIONS:
            # Recent enough that the cross-section check covers it.
            continue
        stale.append({"symbol": symbol, "newest": str(newest.date()),
                      "lag_sessions": lag, "delisted": symbol in ended})
    return stale


#: How many sessions behind the exchange calendar the whole cohort may fall
#: before the run says so. One session is normal before the close; a long
#: holiday weekend adds a few; a week means the feed is not delivering.
COHORT_LAG_LIMIT = 5


def _calendar_lag(newest, today) -> int:
    """Trading sessions between the newest stored bar and today.

    Counted on the stored calendar when it is available, so a weekend or a
    holiday week does not read as a stalled feed. Both arguments are coerced:
    ``now()`` returns a plain ``datetime`` and ``dates.max()`` a ``Timestamp``,
    and only the latter has ``.normalize()``.

    The timezone is dropped first. ``research.now()`` is a Shanghai-aware
    datetime, so ``pd.Timestamp(...).normalize()`` keeps a ``+08:00`` offset
    while ``calendar_dates()`` is naive — comparing the two raises "Invalid
    comparison between dtype=datetime64[us] and Timestamp" rather than
    returning a count. Measured 2026-10-29: ``cohort_freshness`` recorded that
    TypeError instead of a freshness verdict, so the one check that notices a
    fully stopped feed reported nothing at all. The local trading day is what
    this measures, so converting rather than discarding the offset is the
    correct reading.
    """
    def local(value) -> pd.Timestamp:
        stamp = pd.Timestamp(value)
        return stamp.tz_localize(None) if stamp.tzinfo is not None else stamp

    newest = local(newest).normalize()
    today = local(today).normalize()
    from quant_stock.research import calendar_dates
    calendar = calendar_dates()
    if len(calendar):
        elapsed = calendar[(calendar > newest) & (calendar <= today)]
        return int(len(elapsed))
    return int(len(pd.bdate_range(newest, today)) - 1)


def _cohort_freshness(symbols: list[str], today: pd.Timestamp) -> dict:
    """How far the *whole cohort* is behind today, not behind itself.

    ``_stale_symbols`` compares each name against the cohort's newest bar, which
    answers "is one name lagging the others". It cannot see every name stopping
    at once: with all 66 frozen on the same day, each lag is zero and the report
    reads as healthy.

    That is the failure mode an outage actually produces. Measured 2026-10-29:
    with the only two quote providers both refusing this machine, a run would
    have reported ``stale_count: 0`` and ``ok: true`` while the paper ledger
    silently stopped accumulating — and the ledger is the sole forward evidence
    for whether the strategy works.
    """
    paths = {path.stem.replace("_daily", ""): path
             for path in DEFAULT_RAW_DIR.glob("*_daily.parquet")}
    newest = []
    for symbol in symbols:
        path = paths.get(str(symbol).zfill(6))
        if path is None:
            continue
        dates = pd.to_datetime(pd.read_parquet(path, columns=["date"])["date"], errors="coerce")
        if len(dates):
            newest.append(dates.max())
    if not newest:
        return {"newest": None, "lag_sessions": None, "readable": False}
    # Normalise every element before reducing. ``dates.max()`` on a
    # ``datetime64[us]`` column returns a numpy-backed scalar whose comparisons
    # against a pandas ``Timestamp`` raise "Invalid comparison between
    # dtype=datetime64[us] and Timestamp" — measured on this machine, where the
    # whole diagnostic collapsed to a TypeError and reported nothing at all.
    # The failure is silent in the worst way: the one check that notices a
    # completely stopped feed is the one that breaks.
    latest = pd.Timestamp(max(pd.Timestamp(value) for value in newest))
    lag = _calendar_lag(latest, pd.Timestamp(today))
    return {"newest": str(latest.date()), "lag_sessions": lag, "readable": True,
            "stale": lag >= COHORT_LAG_LIMIT}


def step_predict(config: dict) -> dict:
    panel, universe = research_panel(config)
    latest = _panel_latest(panel)
    # The cross-section on the newest session must include every name that
    # traded the session before. A partial download is not a smaller universe,
    # it is a different strategy, so it stops the run rather than shrinking it.
    from quant_stock.cli import _coverage_gaps
    gaps = _coverage_gaps(panel, config)
    if gaps:
        raise RuntimeError(f"最新交易日 {latest} 缺少 {len(gaps)} 只证券的行情：{gaps[:8]}"
                           f"；拒绝在半截数据上生成横截面预测。")
    generate_latest(config)
    candidates = pd.read_csv(PROJECT_ROOT / "outputs" / "research" / "latest_candidates.csv",
                             dtype={"symbol": str})
    return {"panel_latest": latest, "rows": int(len(candidates)),
            "signal_date": str(candidates["signal_date"].iloc[0]) if len(candidates) else None,
            "gate": sorted(candidates["research_gate"].astype(str).unique().tolist())
            if "research_gate" in candidates else []}


def step_etf(config: dict) -> dict:
    """Refresh the fund track and report the newest date per fund.

    Separate from ``fetch`` because it answers a different question. The stock
    fetch feeds a cross-section and its failure mode is a silently shrunken
    universe; a fund has no peers, so what matters is only whether its own
    series reached the newest session and whether the repair still holds.
    """
    from quant_stock.etf import KNOWN_FUNDS, download, load
    reports = {}
    for symbol in KNOWN_FUNDS:
        try:
            # Same source as the stock fetch: BaoStock's free endpoint was
            # blacklisted on 2026-10-29 and no longer answers a login at all.
            result = download(symbol, start_date="20200101",
                              provider=str(config.get("provider", "sina")))
            frame = load(symbol)
            reports[symbol] = {"name": result["name"], "rows": result["rows"],
                               "newest": str(pd.Timestamp(frame["date"].max()).date()),
                               "corporate_actions": len(result["corporate_actions"]),
                               "remaining_breaks": result["remaining_breaks"],
                               "is_st_overridden": result["risk_warning_override"]["raw_nonzero_rows"]}
        except Exception as exc:  # noqa: BLE001 - one fund must not sink the run
            reports[symbol] = {"error": f"{type(exc).__name__}: {exc}"}
    ok = [item for item in reports.values() if "error" not in item]
    return {"funds": reports, "ok": len(ok), "failed": len(reports) - len(ok),
            "newest": max((item["newest"] for item in ok), default=None)}


def step_etf_signal(config: dict) -> dict:
    """Score the newest session on the fund track, beside the stock signal.

    Reported with the same "what did this change" discipline as every other
    stage. The stance is a direction for one instrument and carries no
    cross-sectional meaning; when the gate has not passed it is surfaced as
    unvalidated rather than presented as actionable.
    """
    from quant_stock.etf_research import latest_signal
    result = {}
    for symbol in ("513770",):
        try:
            record = latest_signal(symbol)
            result[symbol] = {"signal_date": record["signal_date"],
                              "score": round(record["score"], 6),
                              "stance": record["stance"],
                              "gate": record["gate"],
                              "validated": record["gate"] == "passed"}
        except FileNotFoundError:
            result[symbol] = {"skipped": "尚未运行 etf-research"}
        except Exception as exc:  # noqa: BLE001 - one fund must not sink the run
            result[symbol] = {"error": f"{type(exc).__name__}: {exc}"}
    return result


def step_settle(config: dict) -> dict:
    before = _ledger_state()
    settle_orders(config)
    after = _ledger_state()
    return {"settled_before": before["settled"], "settled_after": after["settled"],
            "pending_after": after["pending"],
            "newly_settled": after["settled"] - before["settled"]}


def step_orders(config: dict) -> dict:
    before = _ledger_state()
    frame = record_orders(config)
    after = _ledger_state()
    return {"orders_before": before["orders"], "orders_after": after["orders"],
            "recorded_now": after["orders"] > before["orders"],
            "rows_returned": int(len(frame)) if frame is not None else 0}


def main() -> int:
    started = now()
    record: dict = {"started_at": started.isoformat(), "stages": {}, "ok": True, "error": None,
                    "errors": []}

    def attempt(stage: str, function, config: dict) -> dict:
        """Run one stage, record its failure, and let the next stage still run.

        Until 2026-10-28 this was a single try block around all five stages, so
        a cross-section gap raised by ``predict`` also skipped ``settle`` and
        the ledger stopped accumulating for the day. That coupling was wrong:
        settlement reads the *entry* session's quote, which has nothing to do
        with whether today's cross-section is complete. A gap in today's data
        means the signal cannot be produced; it does not mean yesterday's fill
        cannot be priced.

        Each failure is still recorded, and any failure still makes ``ok``
        false — the run is not called successful because the parts that ran
        happened to work.
        """
        try:
            return function(config)
        except Exception as exc:  # noqa: BLE001 - the record is the deliverable
            record["ok"] = False
            record["errors"].append({"stage": stage, "error": f"{type(exc).__name__}: {exc}"})
            if record["error"] is None:
                record["error"] = f"{stage}: {type(exc).__name__}: {exc}"
                record["traceback"] = traceback.format_exc()
            return {"error": f"{type(exc).__name__}: {exc}"}

    try:
        config = _load_config()
        record["stages"]["fetch"] = attempt("fetch", step_fetch, config)
        # Settlement looks backwards at yesterday's entry and is attempted
        # before prediction for that reason: it must not depend on today's
        # cross-section being complete (see ``attempt``).
        record["stages"]["settle"] = attempt("settle", step_settle, config)
        # A symbol that stopped updating but still has rows silently shrinks the
        # cross-section. That is the failure the coverage check inside
        # ``step_predict`` cannot see — it compares the newest session against
        # the one before it, so a name stuck for weeks looks consistent. Stale
        # names are reported here and do not block: a delisted name is supposed
        # to stop, and only the caller knows which is which.
        record["stages"]["predict"] = attempt("predict", step_predict, config)
        # Ordering reads ``latest_candidates.csv``, so it genuinely depends on
        # prediction. A failed predict therefore skips it explicitly rather
        # than attempting it against a stale file and recording yesterday's
        # names as if they were new.
        if record["stages"]["predict"].get("error"):
            record["stages"]["orders"] = {"skipped": "predict 未产出候选，不记录新委托"}
        else:
            record["stages"]["orders"] = attempt("orders", step_orders, config)
        # The fund track is independent of the stock pipeline, so a failure
        # here must not mark the whole run failed — the research cross-section
        # and the paper ledger are still valid without it. That is also why the
        # two fund stages are attempted separately: sharing one ``try`` meant a
        # throw in ``step_etf_signal`` erased the download report that had just
        # succeeded, which is the same coupling this run was refactored to
        # remove for the stock stages.
        try:
            record["stages"]["etf"] = step_etf(config)
        except Exception as exc:  # noqa: BLE001 - see above
            record["stages"]["etf"] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            record["stages"]["etf_signal"] = step_etf_signal(config)
        except Exception as exc:  # noqa: BLE001 - see above
            record["stages"]["etf_signal"] = {"error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:  # noqa: BLE001 - the record is the deliverable
        record["ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    record["finished_at"] = now().isoformat()
    record["failed_stages"] = [item["stage"] for item in record["errors"]]
    record["ledger"] = _ledger_state()
    # Measured here rather than inside ``fetch`` on purpose. A failed download
    # stage returns before it can report anything, and that is exactly the run
    # whose freshness matters most: the files are still on disk, so the age of
    # the newest bar is knowable even when the provider is not.
    try:
        symbols, _ = get_universe(_load_config())
        record["cohort_freshness"] = _cohort_freshness(symbols, now())
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not sink the run
        record["cohort_freshness"] = {"error": f"{type(exc).__name__}: {exc}"}

    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with RUN_LOG.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    fetch = record["stages"].get("fetch", {})
    freshness = record.get("cohort_freshness") or {}
    summary = {
        "ok": record["ok"],
        "error": record["error"],
        "failed_stages": record["failed_stages"],
        "signal_date": record["stages"].get("predict", {}).get("signal_date"),
        "cohort_newest": freshness.get("newest"),
        "cohort_lag_sessions": freshness.get("lag_sessions"),
        "cohort_stale": freshness.get("stale"),
        "newly_settled": record["stages"].get("settle", {}).get("newly_settled"),
        "recorded_now": record["stages"].get("orders", {}).get("recorded_now"),
        "fetch_failed": fetch.get("failed"),
        "fetch_stale": fetch.get("stale_count"),
        "fetch_stale_live": fetch.get("stale_live_count"),
        "etf_ok": record["stages"].get("etf", {}).get("ok"),
        "etf_newest": record["stages"].get("etf", {}).get("newest"),
        "etf_signal": record["stages"].get("etf_signal"),
        "ledger": record["ledger"],
    }
    if fetch.get("stale_live"):
        # Printed, not just logged: a still-listed name that stopped updating is
        # the one condition that degrades quietly, so it must reach the reader
        # of the run rather than sitting in a JSONL nobody opens. Delisted names
        # are excluded — they are supposed to stop, and saying so every morning
        # would train the reader to ignore this line.
        summary["stale_live_detail"] = fetch["stale_live"]
    if freshness.get("stale"):
        # The whole cohort stopped together, which ``_stale_symbols`` cannot
        # report by construction. Without this line the run prints ok: true and
        # stale_count: 0 while the ledger silently stops growing.
        summary["warning"] = (
            f"全部证券的行情都停在 {freshness['newest']}，比今天落后 "
            f"{freshness['lag_sessions']} 个交易日。这不是个别证券的问题，是行情源没在供数；"
            f"模拟盘台账今天不会新增，继续跑下去也只会重复同一天。")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
