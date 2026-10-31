"""Download the whole A-share price history from Sina, concurrently but gently.

``market_data fetch`` works one symbol at a time because BaoStock's session is a
module-level global and the vendor blocks on login frequency. Sina has neither
property: each request is an independent HTTPS GET with no session to share, so
the loop can be parallel.

Concurrency was measured rather than guessed, and deliberately from the low end:
BaoStock's shared anonymous account was blacklisted on 2026-10-29 after a probe
opened 60 logins in three tiers. Here the tiers were 2, 4 and 6 workers over
eight symbols each, and the first one to run was the smallest.

    workers=2  ok=8/8  per-symbol 0.61s  -> 57 min for the market
    workers=4  ok=8/8  per-symbol 0.26s  -> 24 min
    workers=6  ok=8/8  per-symbol 0.28s  -> 26 min

Six bought nothing over four, so the worker count is four: past that the server
is the constraint and the only thing still rising is the chance of being seen as
a scraper.

Writes through the same :func:`market_data.save_bars` path as everything else, so
manifests, hashes and coverage stay consistent with the serial fetcher.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quant_stock import market_data, sina                      # noqa: E402
from quant_stock.research import calendar_dates                # noqa: E402

#: Measured, not chosen. See the module docstring.
DEFAULT_WORKERS = 4


def fetch_one(row: dict, start: str, end: str, calendar) -> dict:
    """One symbol, start to finish. Returns a result dict; never raises for a symbol fact."""
    security_id = row["security_id"]
    try:
        pair = sina.fetch_pair(sina.provider_code(security_id, row["exchange"]))
        pair = pair[(pair["date"] >= pd.Timestamp(start)) & (pair["date"] <= pd.Timestamp(end))]
        if pair.empty:
            raise sina.SeriesUnavailable(
                f"新浪在 {start}–{end} 区间内没有 {security_id} 的行情（该代码在此区间未交易）")
        pair = sina.derive_reference_price(pair)
        pair["tradestatus"] = 1.0
        symbol = row["symbol"]
        raw = market_data.normalize_daily_frame(
            pair[["date", "open", "high", "low", "close", "volume", "preclose", "tradestatus"]], symbol)
        adjusted = market_data.normalize_daily_frame(
            pair[["date", "adj_open", "adj_high", "adj_low", "adj_close", "volume"]]
            .rename(columns={f"adj_{c}": c for c in market_data.PRICES}), symbol)
        adjusted["preclose"] = raw["preclose"].values
        adjusted["tradestatus"] = 1.0
        adjusted["is_st"] = float("nan")
        frame = adjusted.merge(raw[["date", "open", "high", "low", "close"]]
                               .rename(columns={c: f"raw_{c}" for c in ("open", "high", "low", "close")}),
                               on="date", how="left", validate="one_to_one")
        frame["raw_preclose"] = raw["preclose"].values
        frame = sina.restore_suspended_days(frame, calendar,
                                            ipo_date=row["ipo_date"] or None,
                                            out_date=row["out_date"] or None)
        frame = label_current_risk_status(frame, row.get("name"))
        return {"security_id": security_id, "status": "fetched", "frame": frame}
    except sina.SeriesUnavailable as error:
        return {"security_id": security_id, "status": "unsupported", "error": str(error)}
    except Exception as error:                                    # noqa: BLE001 - reported, not raised
        return {"security_id": security_id, "status": "failed",
                "error": f"{type(error).__name__}: {error}"}


def label_current_risk_status(frame: pd.DataFrame, name) -> pd.DataFrame:
    """Mark ``is_st`` on the newest session only, from the inventory's name.

    Deliberately not filled backwards. The name in the inventory is today's
    snapshot, and it is stale for delisted codes: ``600003`` still reads
    "ST东北高" although it left the exchange in 2010, so a name applied to
    history would flag every 2015 bar of a dead company as risk-warned and
    assert something false about days nobody observed.

    The newest row is the one that matters. ``research._candidate_scores`` reads
    ``is_st`` there and nowhere else — "风险警示证券不进入当前新买入候选" — so
    labelling it is the whole purpose of the field, and leaving history unknown
    costs the model nothing.

    A name without "ST" becomes ``0.0``, not blank: "known clean" and "unknown"
    are different states and the candidate filter must not confuse them.
    """
    frame = frame.copy()
    if frame.empty:
        return frame
    # No name is no evidence: leave the newest row unknown rather than calling
    # it clean, because the candidate filter treats 0 as "safe to buy".
    text = str(name or "").strip()
    if not text:
        return frame
    newest = frame["date"].max()
    frame.loc[frame["date"] == newest, "is_st"] = 1.0 if "ST" in text else 0.0
    return frame


def _already_current(meta: dict | None, last: pd.Timestamp) -> bool:
    """Whether a stored symbol needs no refetch.

    "Already current" is not the same as "already correct". The end date says a
    row exists for the newest session; it says nothing about whether that row
    carries its execution fields. Two symbols reached 2026-10-29 with a blank
    ``preclose`` because the reference-price derivation skipped ex-dates, and
    the queue skipped them on the strength of their end date alone — so the
    repair could not be applied by re-running the backfill at all.
    """
    if not meta:
        return False
    if bool(meta.get("missing_execution_fields_at_latest")):
        return False                                  # current but incomplete
    return pd.Timestamp(meta["end_date"]) >= last


def build_queue(root: Path, start: str, end: str, symbols: list[str] | None,
                limit: int | None) -> list[dict]:
    inventory = market_data.load_inventory(root)
    selected = inventory
    if symbols:
        selected = inventory.loc[inventory.security_id.isin(symbols)]
    manifest = market_data._read(root / "data" / "market" / "manifest.json", {"files": {}})["files"]
    queue = []
    for row in selected.to_dict("records"):
        if not sina.supports(row["exchange"]):
            continue                                  # BSE has no Sina series; reported separately
        last = min(pd.Timestamp(end), pd.Timestamp(row["out_date"])) if row.get("out_date") else pd.Timestamp(end)
        meta = manifest.get(row["security_id"])
        if _already_current(meta, last):
            continue
        if pd.Timestamp(row["ipo_date"] or start) > last:
            continue                                  # listed after the window closes
        queue.append(row)
    queue.sort(key=lambda row: (row["exchange"], row["symbol"]))
    return queue[:limit] if limit else queue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--limit", type=int, default=None, help="stop after N symbols (smoke test)")
    parser.add_argument("--symbols", help="comma-separated qualified IDs")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", default="_tmp/backfill_sina.json")
    args = parser.parse_args()

    root = market_data.PROJECT_ROOT
    clock = market_data.now()
    completed = clock.date() - (pd.Timedelta(days=1) if clock.hour < 16 else pd.Timedelta(0))
    end = min(pd.Timestamp(args.end or completed), pd.Timestamp(completed)).strftime("%Y-%m-%d")
    start = pd.Timestamp(args.start).strftime("%Y-%m-%d")

    queue = build_queue(root, start, end, args.symbols.split(",") if args.symbols else None, args.limit)
    calendar = calendar_dates()
    if len(calendar) == 0:
        raise SystemExit("data/calendar.csv is required to tell a halt from a listing gap")

    summary = {"start": start, "end": end, "queued": len(queue), "workers": args.workers,
               "completed": 0, "unsupported": [], "failed": []}
    if args.dry_run:
        summary["security_ids"] = [row["security_id"] for row in queue[:20]]
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    market_data.disk_guard(root)
    started = time.time()
    with market_data.download_lock(root):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(fetch_one, row, start, end, calendar): row for row in queue}
            for done, future in enumerate(as_completed(futures), 1):
                row = futures[future]
                result = future.result()
                if result["status"] == "fetched":
                    try:
                        saved = market_data.save_bars(
                            result["frame"], row["security_id"],
                            {"provider": "sina", "mode": "full_refresh",
                             "request_start": start, "request_end": end,
                             "downloaded_at": market_data.now().isoformat()}, root)
                        summary["completed"] += 1
                        line = f"[{done}/{len(queue)}] {row['security_id']} {saved['rows']} rows"
                    except Exception as error:                   # noqa: BLE001
                        summary["failed"].append({"security_id": row["security_id"],
                                                  "error": f"save: {type(error).__name__}: {error}"})
                        line = f"[{done}/{len(queue)}] {row['security_id']} SAVE FAILED"
                elif result["status"] == "unsupported":
                    summary["unsupported"].append({"security_id": row["security_id"],
                                                   "error": result["error"]})
                    line = f"[{done}/{len(queue)}] {row['security_id']} unsupported"
                else:
                    summary["failed"].append({"security_id": row["security_id"],
                                              "error": result["error"]})
                    line = f"[{done}/{len(queue)}] {row['security_id']} FAILED {result['error'][:60]}"
                if done % 25 == 0 or done == len(queue):
                    elapsed = time.time() - started
                    rate = done / elapsed if elapsed else 0
                    print(f"{line}   [{done}/{len(queue)}, {rate:.1f}/s, 剩余 "
                          f"{(len(queue) - done) / rate / 60:.0f} min]" if rate else line, flush=True)
                elif result["status"] != "fetched":
                    print(line, flush=True)

    summary["elapsed_seconds"] = round(time.time() - started, 1)
    summary["unsupported_count"] = len(summary["unsupported"])
    summary["failed_count"] = len(summary["failed"])
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    market_data.write_coverage(root, verify_hashes=False)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("unsupported", "failed")},
                     ensure_ascii=False, indent=2))
    print(f"detail -> {args.report}")


if __name__ == "__main__":
    main()
