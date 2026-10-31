"""Prepare a candidate A-share security inventory, without modifying research data.

This is a coverage audit, not proof of complete historical market membership.

The BaoStock master carries only ``sh.``/``sz.`` codes, so BSE securities come
from a separate, explicitly labelled exchange source and are merged by security
key. Neither source establishes complete historical membership; a count of
master rows is never presented as verified price or training coverage.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import uuid

import pandas as pd

from quant_stock.data import PROJECT_ROOT

SHANGHAI = timezone(timedelta(hours=8))
BSE_CODE_FAMILIES = ("4", "8", "920")
BSE_PROVIDER = "akshare.stock_info_bj_name_code"
INVENTORY_COLUMNS = ["security_key", "provider_code", "exchange", "symbol", "board", "name",
                     "ipo_date", "out_date", "source_type", "source_status", "as_of",
                     "listing_interval_state", "local_daily_file_present", "historical_code_mapping_verified"]


def classify_security(code: str, security_type: str) -> tuple[str, str] | None:
    """Keep declared stocks in explicit A-share code families; never infer market from digits alone.

    The code must already be exchange-qualified. The BSE listing endpoint returns
    bare six-digit codes, and the exchange qualification for those comes from the
    endpoint itself (see :func:`qualify_bse_symbol`), never from the digits.
    """
    if str(security_type).strip() != "1":
        return None
    parts = str(code).lower().strip().split(".")
    if len(parts) != 2 or len(parts[1]) != 6 or not parts[1].isdigit():
        return None
    market, symbol = parts
    if market == "sh" and symbol.startswith(("688", "689")):
        return "SSE", "STAR"
    if market == "sh" and symbol.startswith(("600", "601", "603", "605")):
        return "SSE", "MAIN"
    if market == "sz" and symbol.startswith(("300", "301", "302")):
        return "SZSE", "CHINEXT"
    if market == "sz" and symbol.startswith(("000", "001", "002", "003")):
        return "SZSE", "MAIN"
    if market == "bj" and symbol.startswith(BSE_CODE_FAMILIES):
        return "BSE", "BSE"
    return None


def qualify_bse_symbol(code: str) -> str | None:
    """Qualify a bare code from the BSE listing endpoint as ``bj.<symbol>``.

    The market is taken from the source endpoint, not inferred from the digits;
    the result still has to pass :func:`classify_security`'s family check.
    A non-integer string is rejected rather than salvaged: taking the last dotted
    part would turn ``920001.0`` into ``bj.000000``.
    """
    text = str(code).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit() or len(text) > 6:
        return None
    return f"bj.{text.zfill(6)}"


def prepare_inventory(basic: pd.DataFrame, as_of: str, root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"code", "code_name", "ipoDate", "outDate", "type", "status"}
    if not required.issubset(basic):
        raise ValueError(f"Security master missing fields: {sorted(required - set(basic))}")
    source = basic.fillna("").astype(str).copy()
    if source.code.duplicated().any():
        raise ValueError("Duplicate provider security codes; resolve source conflict before inventory")
    rows, rejected = [], []
    day = pd.Timestamp(as_of).normalize()
    for row in source.to_dict("records"):
        classification = classify_security(row["code"], row["type"])
        if classification is None:
            rejected.append({**row, "exclusion_reason": "not a declared stock in supported A-share code families"})
            continue
        exchange, board = classification
        symbol = row["code"].split(".")[1]
        ipo = pd.to_datetime(row["ipoDate"], errors="coerce")
        out = pd.to_datetime(row["outDate"], errors="coerce")
        if pd.isna(ipo) or (row["outDate"] and pd.isna(out)) or (pd.notna(out) and out < ipo):
            membership = "unknown_dates"
        elif day < ipo:
            membership = "not_yet_listed"
        elif pd.notna(out) and day >= out:
            membership = "delisted_by_date"
        elif row["status"] == "0" and pd.isna(out):
            membership = "unknown_delisting_date"
        else:
            membership = "within_reported_listing_interval"
        rows.append({"security_key": f"{exchange}:{symbol}", "provider_code": row["code"],
                     "exchange": exchange, "symbol": symbol, "board": board,
                     "name": row["code_name"], "ipo_date": row["ipoDate"], "out_date": row["outDate"],
                     "source_type": row["type"], "source_status": row["status"],
                     "as_of": str(day.date()), "listing_interval_state": membership,
                     "local_daily_file_present": (root / "data" / "raw" / f"{symbol}_daily.parquet").is_file(),
                     "historical_code_mapping_verified": False})
    if not rows:
        raise ValueError("No eligible A-share candidate securities in source")
    return (pd.DataFrame(rows).sort_values(["exchange", "symbol"]).reset_index(drop=True),
            pd.DataFrame(rejected))


def prepare_bse_inventory(listing: pd.DataFrame, as_of: str, root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build BSE rows from one exchange listing response.

    The endpoint reports current listed companies only: it carries no delisting
    status, so a security's post-observation status stays explicitly unreported
    rather than being guessed from its presence in the list.
    """
    required = {"证券代码", "证券简称", "上市日期"}
    if not required.issubset(listing.columns):
        raise ValueError(f"BSE listing missing fields: {sorted(required - set(listing.columns))}")
    source = listing.fillna("").astype(str).copy()
    qualified = source["证券代码"].map(qualify_bse_symbol)
    if qualified.duplicated().any():
        raise ValueError("Duplicate BSE security codes; resolve source conflict before inventory")
    day = pd.Timestamp(as_of).normalize()
    rows, rejected = [], []
    for record, code in zip(source.to_dict("records"), qualified):
        classification = classify_security(code, "1") if code else None
        if classification is None:
            rejected.append({**record, "exclusion_reason": "not a declared stock in supported BSE code families"})
            continue
        exchange, board = classification
        symbol = code.split(".")[1]
        ipo = pd.to_datetime(record.get("上市日期", ""), errors="coerce")
        if pd.isna(ipo):
            membership = "unknown_dates"
        elif day < ipo:
            membership = "not_yet_listed"
        else:
            # Presence in a current-company list is not evidence the security is
            # still listed on the audit date, and the source reports no status.
            membership = "within_reported_interval_status_unreported"
        rows.append({"security_key": f"{exchange}:{symbol}", "provider_code": code,
                     "exchange": exchange, "symbol": symbol, "board": board,
                     "name": record.get("证券简称", ""), "ipo_date": record.get("上市日期", ""),
                     "out_date": "", "source_type": "1", "source_status": "not_reported",
                     "as_of": str(day.date()), "listing_interval_state": membership,
                     "local_daily_file_present": _local_daily_file_present(root, exchange, symbol),
                     "historical_code_mapping_verified": False})
    if not rows:
        raise ValueError("No eligible BSE candidate securities in source")
    return (pd.DataFrame(rows, columns=INVENTORY_COLUMNS).sort_values(["exchange", "symbol"]).reset_index(drop=True),
            pd.DataFrame(rejected))


def _local_daily_file_present(root: Path, exchange: str, symbol: str) -> bool:
    """Existing-file check only. BSE bars, when any exist, live in the phase-two partition."""
    if (root / "data" / "raw" / f"{symbol}_daily.parquet").is_file():
        return True
    return (root / "data" / "market" / "bars" / f"{exchange}_{symbol}.parquet").is_file()


def merge_inventory(existing: pd.DataFrame | None, roster: pd.DataFrame,
                    bse: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Union the refreshed roster with prior rows and the BSE rows, keyed by security_key.

    Rows already in the table are never dropped: a key that disappears from the
    current provider response is retained unchanged and counted, not silently
    removed. Only equal keys are replaced by the freshly derived row.
    """
    base = {row["security_key"]: {column: row.get(column, "") for column in INVENTORY_COLUMNS}
            for row in roster.to_dict("records")}
    prior_sse_szse = set()
    prior_bse = set()
    retained_prior = []
    if existing is not None and len(existing):
        for row in existing.to_dict("records"):
            key = row.get("security_key")
            if not key:
                continue
            (prior_bse if str(row.get("exchange")) == "BSE" else prior_sse_szse).add(key)
            if key in base:
                continue
            base[key] = {column: row.get(column, "") for column in INVENTORY_COLUMNS}
            if str(row.get("exchange")) != "BSE":
                retained_prior.append(key)
    bse_added, bse_updated = [], []
    for row in bse.to_dict("records") if len(bse) else []:
        key = row["security_key"]
        (bse_updated if key in base else bse_added).append(key)
        base[key] = {**base.get(key, {}), **{column: row.get(column, "") for column in INVENTORY_COLUMNS}}
    merged = pd.DataFrame(base.values(), columns=INVENTORY_COLUMNS)
    merged = merged.sort_values(["exchange", "symbol"]).reset_index(drop=True)
    missing = prior_sse_szse - set(merged.loc[~merged.exchange.eq("BSE"), "security_key"])
    if missing:
        raise RuntimeError(f"Merge would drop existing SSE/SZSE rows: {sorted(missing)[:8]}")
    stats = {"roster_rows": len(roster), "prior_rows": 0 if existing is None else len(existing),
             "prior_sse_szse_rows": len(prior_sse_szse), "prior_bse_rows": len(prior_bse),
             "retained_prior_rows_not_in_current_source": len(retained_prior),
             "retained_prior_keys": retained_prior[:50], "bse_rows_added": len(bse_added),
             "bse_rows_refreshed": len(bse_updated), "merged_rows": len(merged)}
    return merged, stats


def _source_snapshot(destination: Path, name: str, frame: pd.DataFrame) -> tuple[str, str]:
    """Content-addressed copy of one raw provider response; never overwritten."""
    payload = frame.to_csv(index=False).encode("utf-8-sig")
    digest = hashlib.sha256(payload).hexdigest()
    path = destination / "sources" / f"{name}_{digest}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
    return str(path), digest


def load_cached_bse_snapshot(destination: Path) -> tuple[pd.DataFrame, dict] | tuple[None, dict]:
    """Newest BSE snapshot whose bytes still match its content-addressed name."""
    folder = destination / "sources"
    candidates = sorted(folder.glob("bse_stock_info_*.csv"), key=lambda path: path.stat().st_mtime)
    for path in reversed(candidates):
        digest = path.stem.rsplit("_", 1)[-1]
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            continue
        return pd.read_csv(path, dtype=str).fillna(""), {"snapshot": str(path), "sha256": digest}
    return None, {}


def refresh_bse_listing() -> pd.DataFrame:
    """Fetch the BSE current listing once, with a bounded request and no retry."""
    import akshare as ak
    from quant_stock.market_data import bounded_http
    with bounded_http(30):
        return ak.stock_info_bj_name_code()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_csv(path: Path, frame: pd.DataFrame, *, archive_previous: bool = False) -> Path | None:
    """Write the frame atomically, optionally archiving the bytes it replaces.

    The archive is taken only when the contents actually change. An earlier
    version archived unconditionally, so every re-run of an idempotent build
    left a "previous" snapshot byte-identical to the file it preceded — which
    reads, to anyone auditing the directory later, as evidence of a change that
    never happened. Comparing the serialized bytes is the only reliable test:
    the frame's ``as_of`` column means content and time cannot be told apart by
    inspecting the data.

    Returns the archive path, or ``None`` when nothing was archived (no prior
    file, or the prior file was already byte-identical to this one).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        archive = None
        if archive_previous and path.is_file():
            previous = path.read_bytes()
            if previous != temporary.read_bytes():
                digest = hashlib.sha256(previous).hexdigest()
                archive = path.parent / "snapshots" / "metadata" / digest / path.name
                archive.parent.mkdir(parents=True, exist_ok=True)
                if not archive.exists():
                    archive.write_bytes(previous)
        temporary.replace(path)
        return archive
    finally:
        temporary.unlink(missing_ok=True)


def refresh_basic() -> pd.DataFrame:
    # One connection, sequential metadata only. No concurrent provider sessions or retries.
    import baostock as bs
    from quant_stock.data import _close_baostock_session, _configure_socket_timeout, result_frame
    login = bs.login()
    if login.error_code != "0":
        raise ConnectionError(f"BaoStock login failed: {login.error_code} {login.error_msg}")
    _configure_socket_timeout(30.0)
    try:
        return result_frame(bs.query_stock_basic())
    finally:
        _close_baostock_session()


def _bse_rows(destination: Path, root: Path, as_of: str, refresh_bse: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One explicit BSE source branch: refresh or replay, then derive rows.

    A snapshot is validated before it is stored, and a failed refresh falls back
    to the newest intact snapshot. If neither exists, BSE stays explicitly
    uncaptured — never silently reported as an exchange with zero securities.
    """
    error = None
    if refresh_bse:
        try:
            listing = refresh_bse_listing()
            # Validate before accepting this independent source snapshot.
            rows, rejected = prepare_bse_inventory(listing, as_of, root)
            snapshot, digest = _source_snapshot(destination, "bse_stock_info", listing)
            return rows, rejected, {"status": "refreshed", "provider": BSE_PROVIDER, "source_rows": len(listing),
                                    "snapshot": snapshot, "sha256": digest, "error": None}
        except Exception as caught:
            error = f"{type(caught).__name__}: {caught}"
    listing, cached = load_cached_bse_snapshot(destination)
    if listing is None:
        return (pd.DataFrame(columns=INVENTORY_COLUMNS), pd.DataFrame(),
                {"status": "not_captured" if error is None else "refresh_failed_no_cached_snapshot",
                 "provider": BSE_PROVIDER, "source_rows": 0, "snapshot": None, "sha256": None, "error": error})
    rows, rejected = prepare_bse_inventory(listing, as_of, root)
    return rows, rejected, {**cached, "status": "refresh_failed_cached_snapshot_used" if error else "cached_snapshot",
                            "provider": BSE_PROVIDER, "source_rows": len(listing), "error": error}


def run(root: Path = PROJECT_ROOT, *, refresh: bool = False, refresh_bse: bool = False,
        as_of: str | None = None) -> dict:
    root = Path(root)
    checked = datetime.now(SHANGHAI)
    as_of = as_of or checked.date().isoformat()
    destination = root / "data" / "market_inventory"
    inventory_path = destination / "securities.csv"
    source_path = root / "data" / "stock_basic.csv"
    refresh_error = None
    source_status = "cached_master"
    payload = None
    if refresh:
        try:
            fresh = refresh_basic()
            # Validate before accepting this independent source snapshot.
            prepare_inventory(fresh, as_of, root)
            payload = fresh.to_csv(index=False).encode("utf-8-sig")
            source_status = "refreshed_master"
        except Exception as error:
            refresh_error = f"{type(error).__name__}: {error}"
            source_status = "refresh_failed_cached_master_used"
    if payload is None:
        if not source_path.is_file():
            failure = {"checked_at": checked.isoformat(), "status": "source_unavailable",
                       "refresh_error": refresh_error, "complete_all_a_coverage_verified": False}
            _atomic_json(root / "reports" / "MARKET_INVENTORY.json", failure)
            return failure
        payload = source_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    snapshot = destination / "sources" / f"stock_basic_{digest}.csv"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if not snapshot.exists():
        # Exclusive creation preserves the original bytes in content-addressed snapshots.
        with snapshot.open("xb") as stream:
            stream.write(payload)
    basic = pd.read_csv(snapshot, dtype=str).fillna("")
    roster, excluded = prepare_inventory(basic, as_of, root)
    bse, bse_excluded, bse_source = _bse_rows(destination, root, as_of, refresh_bse)
    existing = pd.read_csv(inventory_path, dtype=str).fillna("") if inventory_path.is_file() else None
    inventory, merge_stats = merge_inventory(existing, roster, bse)
    archived = _atomic_csv(inventory_path, inventory, archive_previous=True)
    _atomic_csv(destination / "excluded.csv", excluded)
    if len(bse_excluded):
        _atomic_csv(destination / "excluded_bse.csv", bse_excluded)
    counts = []
    for market in ("SSE", "SZSE", "BSE"):
        section = inventory.loc[inventory.exchange.eq(market)]
        entry = {"exchange": market, "candidate_securities": len(section),
                 "source_delisted_securities": int(section.source_status.eq("0").sum()),
                 "local_daily_files_present": int(section.local_daily_file_present.sum()),
                 "coverage_verified": False}
        if market == "BSE":
            entry["source_captured"] = bse_source["status"] in ("refreshed", "cached_snapshot",
                                                                 "refresh_failed_cached_snapshot_used")
            entry["source_status_reported_by_provider"] = False
            entry["historical_daily_rows_verified"] = False
        counts.append(entry)
    previous_sse_szse = None if existing is None else int(existing.exchange.isin(["SSE", "SZSE"]).sum())
    report = {
        "schema_version": 1, "checked_at": checked.isoformat(), "as_of": as_of,
        "status": "inventory_prepared_coverage_incomplete", "source_status": source_status,
        "source_provider": "baostock", "source_snapshot": str(snapshot), "source_sha256": digest,
        "cached_master_mtime": datetime.fromtimestamp(source_path.stat().st_mtime, SHANGHAI).isoformat() if source_path.exists() else None,
        "refresh_error": refresh_error, "source_rows": len(basic), "candidate_a_share_securities": len(inventory),
        "excluded_rows": len(excluded), "exchanges": counts,
        "bse_source": {**bse_source, "rows": len(bse)},
        "merge": {**merge_stats, "previous_securities_file": str(inventory_path) if existing is not None else None,
                  "previous_securities_archived_to": None if archived is None else str(archived),
                  "previous_sse_szse_rows": previous_sse_szse},
        "listing_interval_states": {str(key): int(value) for key, value in inventory.listing_interval_state.value_counts().items()},
        "outputs": {"securities": str(inventory_path), "excluded": str(destination / "excluded.csv")},
        "complete_all_a_coverage_verified": False, "full_market_training_started": False,
        "limitations": [
            "Candidate inventory from one BaoStock master plus one BSE exchange listing snapshot, not independently reconciled with all exchange listings.",
            "Listing intervals are source metadata, not reconstructed daily membership or trading eligibility.",
            "Current status is retained for audit and does not exclude delisted securities from the inventory.",
            "Exchange and code keys are not stable issuer IDs across code migration; historical mapping is unverified.",
            "Local daily file presence does not establish identity, date coverage, execution fields, or model eligibility.",
            "Terminal delisting cash/merger settlement and BSE historical data coverage are unverified.",
            "Cached source modification time is filesystem metadata, not proof of original publication or availability.",
            "The BSE listing endpoint reports current companies only: it provides no delisting status, so BSE source_status is 'not_reported' and out_date stays empty.",
            "北交所行情历史在 baostock 与东方财富两个来源下均未获取成功，因此北交所证券只进入主表，不进入任何训练候选。",
            "BSE:920002 alone has a local bar file (583 rows, 2024-05-30..2026-10-26, Eastmoney, captured 2026-10-27 before the proxy failure). It has no tradestatus/is_st/raw_preclose field, so it yields zero usable labels, is absent from every fitted and evaluated training set, and appears only as a same-day score row in latest_predictions. The remaining 352 BSE securities have no local quote file at all.",
            "BaoStock rejects every bj.* code with 10004011, and Eastmoney now fails from this machine for SSE/SZSE symbols too, so the BSE quote gap cannot currently be re-tested or closed from this environment.",
            "All 353 BSE rows returned on 2026-10-28 are 920-prefixed; the 4xx/8xx BSE families are recognized by the classifier but this source returned none, so whether they still exist and how an old 4xx/8xx code maps to its 920 code is unverified.",
        ],
    }
    run_name = f"{checked.strftime('%Y%m%dT%H%M%S%f')}_{digest[:12]}.json"
    _atomic_json(root / "reports" / "market_inventory_runs" / run_name, report)
    _atomic_json(root / "reports" / "MARKET_INVENTORY.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Refresh only security metadata in one sequential BaoStock session")
    parser.add_argument("--refresh-bse", action="store_true",
                        help="Fetch the BSE current-company listing once; without it the newest saved snapshot is replayed")
    parser.add_argument("--as-of", help="Date for auditing reported listing intervals; not historical membership verification")
    args = parser.parse_args()
    report = run(refresh=args.refresh, refresh_bse=args.refresh_bse, as_of=args.as_of)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] == "source_unavailable":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
