from __future__ import annotations

import json
from pathlib import Path

import baostock as bs
import pandas as pd

from .data import (DEFAULT_RAW_DIR, PROJECT_ROOT, _close_baostock_session,
                   _configure_socket_timeout, _utc_now, _write_json, download_many,
                   normalize_symbol, result_frame)


def fetch_trade_calendar(start_date: str = "2015-01-01", end_date: str = "2027-01-31") -> dict:
    login = bs.login()
    if login.error_code != "0":
        raise ConnectionError(f"BaoStock login failed: {login.error_msg}")
    _configure_socket_timeout()
    try:
        frame = result_frame(bs.query_trade_dates(start_date=start_date, end_date=end_date))
    finally:
        _close_baostock_session()
    frame = frame.rename(columns={"calendar_date": "date"})
    if frame.empty:
        raise ValueError("Trading calendar is unavailable")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["is_trading_day"] = pd.to_numeric(frame["is_trading_day"], errors="coerce")
    root = PROJECT_ROOT / "data"
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / "calendar.csv", index=False, encoding="utf-8-sig")
    summary = {"provider": "baostock", "downloaded_at": _utc_now(), "requested_end": end_date,
               "start": frame["date"].min().strftime("%Y-%m-%d"), "end": frame["date"].max().strftime("%Y-%m-%d"),
               "rows": len(frame), "future_dates_known": bool((frame["date"] > pd.Timestamp.today().normalize()).any()),
               "note": "Only returned exchange-calendar dates are known; dates outside this file are unknown."}
    _write_json(root / "calendar_metadata.json", summary)
    return summary


def next_trading_date(after: str | pd.Timestamp, path: Path | None = None) -> pd.Timestamp | None:
    path = Path(path or (PROJECT_ROOT / "data" / "calendar.csv"))
    if not path.exists():
        return None
    frame = pd.read_csv(path, parse_dates=["date"])
    known = frame.loc[(frame["date"] > pd.Timestamp(after).normalize()) & (pd.to_numeric(frame["is_trading_day"], errors="coerce") == 1), "date"]
    return known.min() if not known.empty else None


def fetch_historical_cohort(as_of: str = "2015-01-05", limit: int = 60, end_date: str = "today", download: bool = True) -> dict:
    """Fix a cohort using a historical snapshot, without today's status filtering.

    This is not a reconstruction of the index's subsequent dynamic membership.
    """
    if not 1 <= limit <= 300:
        raise ValueError("limit must be between 1 and 300")
    as_of = pd.Timestamp(as_of).strftime("%Y-%m-%d")
    end_date = pd.Timestamp.today().strftime("%Y-%m-%d") if end_date == "today" else pd.Timestamp(end_date).strftime("%Y-%m-%d")
    login = bs.login()
    if login.error_code != "0":
        raise ConnectionError(f"BaoStock login failed: {login.error_msg}")
    _configure_socket_timeout()
    try:
        members = result_frame(bs.query_hs300_stocks(date=as_of))
        if members.empty or "updateDate" not in members or (pd.to_datetime(members["updateDate"]) > pd.Timestamp(as_of)).any():
            raise ValueError("Historical membership cannot be verified: empty or future snapshot returned")
        members["symbol"] = members["code"].map(normalize_symbol)
        members = members.sort_values("symbol").reset_index(drop=True)
        selected = members.head(limit).copy()
        basic = result_frame(bs.query_stock_basic())
    finally:
        _close_baostock_session()
    root = PROJECT_ROOT / "data"
    root.mkdir(parents=True, exist_ok=True)
    snapshot_path = root / f"hs300_members_{as_of}.csv"
    members.to_csv(snapshot_path, index=False, encoding="utf-8-sig")
    basic.to_csv(root / "stock_basic.csv", index=False, encoding="utf-8-sig")
    if not basic.empty:
        basic["symbol"] = basic["code"].map(normalize_symbol)
        # Index and stock code numbers can overlap; securities must match exchange and code.
        selected = selected.merge(basic[["code", "ipoDate", "outDate", "type", "status"]], on="code", how="left", validate="one_to_one")
    value = {
        "schema_version": 1, "type": "fixed_historical_cohort", "as_of": as_of,
        "created_at": _utc_now(), "provider": "baostock", "membership_snapshot": str(snapshot_path.relative_to(PROJECT_ROOT)),
        "membership_count": len(members), "selected_symbols": selected["symbol"].tolist(),
        "selection_method": f"first {limit} codes sorted ascending from historical HS300 snapshot; no current status filter",
        "members": selected.fillna("").to_dict(orient="records"),
        "security_names": dict(zip(selected["symbol"], selected["code_name"])),
        "historical_snapshot_verified": True,
        "limitations": [
            "Fixed historical cohort, not the evolving historical HS300 index and not all A shares.",
            "Code-order subset is concentrated and does not represent the whole market.",
            "Provider history has not been independently reconciled with exchange constituent notices.",
            "Delisted names remain selected; missing terminal prices or cash settlement require explicit handling.",
        ],
        "delisted_selected": selected.loc[selected.get("status", pd.Series(index=selected.index, dtype=str)) == "0", "symbol"].tolist(),
        "research_only": True,
    }
    _write_json(root / "universe.json", value)
    if download:
        paths, failures = download_many(value["selected_symbols"], as_of, end_date, output_dir=DEFAULT_RAW_DIR)
        value["downloaded_symbols"] = [p.stem.replace("_daily", "") for p in paths]
        value["failed_symbols"] = [{"symbol": s, "error": e} for s, e in failures]
        _write_json(root / "universe.json", value)
    return value


def load_universe(path: Path | None = None) -> dict:
    path = Path(path or (PROJECT_ROOT / "data" / "universe.json"))
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
