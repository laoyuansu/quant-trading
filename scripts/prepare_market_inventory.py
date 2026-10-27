"""Prepare a candidate A-share security inventory, without modifying research data.

This is a coverage audit, not proof of complete historical market membership.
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


def classify_security(code: str, security_type: str) -> tuple[str, str] | None:
    """Keep declared stocks in explicit A-share code families; never infer market from digits alone."""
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
    if market == "bj" and symbol.startswith(("4", "8", "920")):
        return "BSE", "BSE"
    return None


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


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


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


def run(root: Path = PROJECT_ROOT, *, refresh: bool = False, as_of: str | None = None) -> dict:
    root = Path(root)
    checked = datetime.now(SHANGHAI)
    as_of = as_of or checked.date().isoformat()
    destination = root / "data" / "market_inventory"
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
    inventory, excluded = prepare_inventory(basic, as_of, root)
    _atomic_csv(destination / "securities.csv", inventory)
    _atomic_csv(destination / "excluded.csv", excluded)
    counts = []
    for market in ("SSE", "SZSE", "BSE"):
        section = inventory.loc[inventory.exchange.eq(market)]
        counts.append({"exchange": market, "candidate_securities": len(section),
                       "source_delisted_securities": int(section.source_status.eq("0").sum()),
                       "local_daily_files_present": int(section.local_daily_file_present.sum()),
                       "coverage_verified": False})
    report = {
        "schema_version": 1, "checked_at": checked.isoformat(), "as_of": as_of,
        "status": "inventory_prepared_coverage_incomplete", "source_status": source_status,
        "source_provider": "baostock", "source_snapshot": str(snapshot), "source_sha256": digest,
        "cached_master_mtime": datetime.fromtimestamp(source_path.stat().st_mtime, SHANGHAI).isoformat() if source_path.exists() else None,
        "refresh_error": refresh_error, "source_rows": len(basic), "candidate_a_share_securities": len(inventory),
        "excluded_rows": len(excluded), "exchanges": counts,
        "listing_interval_states": {str(key): int(value) for key, value in inventory.listing_interval_state.value_counts().items()},
        "outputs": {"securities": str(destination / "securities.csv"), "excluded": str(destination / "excluded.csv")},
        "complete_all_a_coverage_verified": False, "full_market_training_started": False,
        "limitations": [
            "Candidate inventory from one provider master, not independently reconciled with all exchange listings.",
            "Listing intervals are source metadata, not reconstructed daily membership or trading eligibility.",
            "Current status is retained for audit and does not exclude delisted securities from the inventory.",
            "Exchange and code keys are not stable issuer IDs across code migration; historical mapping is unverified.",
            "Local daily file presence does not establish identity, date coverage, execution fields, or model eligibility.",
            "Terminal delisting cash/merger settlement and BSE historical data coverage are unverified.",
            "Cached source modification time is filesystem metadata, not proof of original publication or availability.",
        ],
    }
    run_name = f"{checked.strftime('%Y%m%dT%H%M%S%f')}_{digest[:12]}.json"
    _atomic_json(root / "reports" / "market_inventory_runs" / run_name, report)
    _atomic_json(root / "reports" / "MARKET_INVENTORY.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Refresh only security metadata in one sequential BaoStock session")
    parser.add_argument("--as-of", help="Date for auditing reported listing intervals; not historical membership verification")
    args = parser.parse_args()
    report = run(refresh=args.refresh, as_of=args.as_of)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] == "source_unavailable":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
