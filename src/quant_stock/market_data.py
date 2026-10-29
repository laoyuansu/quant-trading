"""Separate, resumable market-data workspace. Phase-one artifacts are read-only.

Exchange-qualified code keys are deliberately not claimed to be permanent issuer IDs.
Metadata coverage, price coverage, and executable-price coverage are distinct.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
import pandas as pd
import requests

from .data import (PROJECT_ROOT, normalize_daily_frame, result_frame, _configure_socket_timeout,
                   _close_baostock_session, _login_or_raise, ProviderBlocked,
                   baostock_login)

SHANGHAI = timezone(timedelta(hours=8))
EXECUTION_FIELDS = ["raw_open", "raw_close", "raw_preclose", "tradestatus", "is_st"]
PRICES = ["open", "high", "low", "close", "preclose"]
EXCHANGES = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}


def now() -> datetime:
    return datetime.now(SHANGHAI)


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def _read(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _log(root: Path, name: str, record: dict) -> None:
    path = root / "data" / "market" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"at": now().isoformat(), **record}, ensure_ascii=False, default=str) + "\n")


def parse_security_id(security_id: str) -> tuple[str, str]:
    parts = str(security_id).strip().upper().split(":")
    if len(parts) != 2 or parts[0] not in EXCHANGES or len(parts[1]) != 6 or not parts[1].isdigit():
        raise ValueError(f"Use exchange-qualified security ID, e.g. SSE:600000: {security_id!r}")
    exchange, symbol = parts
    families = {"SSE": ("600", "601", "603", "605", "688", "689"),
                "SZSE": ("000", "001", "002", "003", "300", "301", "302"), "BSE": ("4", "8", "920")}
    if not symbol.startswith(families[exchange]):
        raise ValueError(f"Code is not in a supported A-share family for {exchange}: {symbol}")
    return exchange, symbol


def provider_code(security_id: str) -> str:
    exchange, symbol = parse_security_id(security_id)
    return f"{EXCHANGES[exchange]}.{symbol}"


def security_path(security_id: str, root: Path = PROJECT_ROOT) -> Path:
    exchange, symbol = parse_security_id(security_id)
    return Path(root) / "data" / "market" / "bars" / f"{exchange}_{symbol}.parquet"


def load_security_bars(security_id: str, root: Path = PROJECT_ROOT) -> pd.DataFrame:
    path = security_path(security_id, root)
    metadata = _read(Path(root) / "data" / "market" / "manifest.json", {"files": {}}).get("files", {}).get(security_id)
    if metadata is None or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError(f"Stored security content hash mismatch: {security_id}")
    frame = pd.read_parquet(path)
    if "security_id" not in frame or not frame.security_id.eq(security_id).all():
        raise ValueError(f"Stored security identity mismatch: {security_id}")
    frame["date"] = pd.to_datetime(frame.date)
    return frame.sort_values("date").reset_index(drop=True)


def load_inventory(root: Path = PROJECT_ROOT) -> pd.DataFrame:
    path = Path(root) / "data" / "market" / "securities.csv"
    if not path.exists():
        raise FileNotFoundError("Run market_data.py master first")
    return pd.read_csv(path, dtype=str).fillna("")


def _source_snapshot(root: Path, name: str, frame: pd.DataFrame) -> tuple[str, str]:
    payload = frame.to_csv(index=False).encode("utf-8-sig")
    digest = hashlib.sha256(payload).hexdigest()
    path = Path(root) / "data" / "market" / "sources" / name / f"{digest}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
    return str(path), digest


class ProviderRestricted(RuntimeError):
    pass


#: BaoStock error codes that describe the *symbol*, not the run.
#:
#: ``10004011`` is what every ``bj.*`` code returns: the provider has no Beijing
#: exchange at all. ``10002007`` is a dropped connection on a long query, and it
#: is returned most often for the longest histories — the 2015-onward ones.
#: Both used to be counted as ordinary failures, which had a consequence that
#: only showed up at scale: the queue is sorted by exchange, so all 353 BSE names
#: come first, three of them exhaust ``max_failures``, and the run stops before a
#: single SSE or SZSE name is attempted. Measured 2026-10-29: a 6-symbol run
#: queued BSE:920000..920002 and completed **0**.
#:
#: ``10001001`` (session expired) is deliberately *not* here: that one says the
#: session died, so the next symbol would fail the same way and stopping is right.
SYMBOL_LEVEL_ERRORS = ("10004011",)


def is_symbol_level_failure(error: Exception) -> bool:
    """Whether the provider rejected this symbol in particular.

    Such a symbol is recorded and skipped; it must not consume the run's failure
    budget, which exists to catch a source that has stopped answering.
    """
    if isinstance(error, NotImplementedError):
        return True
    text = str(error)
    return any(code in text for code in SYMBOL_LEVEL_ERRORS)


@contextmanager
def bounded_http(seconds: float = 15):
    """Bound AKShare's requests lacking a timeout; never retry restriction responses."""
    original = requests.sessions.Session.request
    def request(session, method, url, **kwargs):
        kwargs["timeout"] = min(float(kwargs.get("timeout") or seconds), seconds)
        response = original(session, method, url, **kwargs)
        if response.status_code in (401, 403, 429):
            raise ProviderRestricted(f"HTTP {response.status_code} from {url}; source stopped")
        response.raise_for_status()
        return response
    requests.sessions.Session.request = request
    try:
        yield
    finally:
        requests.sessions.Session.request = original


def build_master(root: Path = PROJECT_ROOT, refresh: bool = False, replay_sources: bool = False) -> dict:
    """Merge reported historical master with current exchange lists, retaining retired rows."""
    root = Path(root)
    seed_path = root / "data" / "market_inventory" / "securities.csv"
    if not seed_path.exists():
        raise FileNotFoundError("Run scripts/prepare_market_inventory.py first")
    seed = pd.read_csv(seed_path, dtype=str).fillna("")
    seed_ids = set(seed.get("security_id", seed.get("security_key", pd.Series(dtype=str))))
    rows = {}
    for row in seed.to_dict("records"):
        security_id = row.get("security_id") or row["security_key"]
        parse_security_id(security_id)
        rows[security_id] = {"security_id": security_id, "exchange": row["exchange"], "symbol": row["symbol"],
                             "name": row["name"], "ipo_date": row["ipo_date"], "out_date": row["out_date"],
                             "source_status": row["source_status"], "board": row["board"],
                             "sources": "baostock_cached_master", "observed_at": now().isoformat(),
                             "historical_code_mapping_verified": False}
    # Keep previous independently acquired securities even when refresh fails.
    prior = root / "data" / "market" / "securities.csv"
    if prior.exists():
        for row in pd.read_csv(prior, dtype=str).fillna("").to_dict("records"):
            rows.setdefault(row["security_id"], row)
    sources, observations = [], []
    if refresh or replay_sources:
        import akshare as ak
        jobs = [("sse_main", "SSE", "MAIN", lambda: ak.stock_info_sh_name_code(symbol="主板A股")),
                ("sse_star", "SSE", "STAR", lambda: ak.stock_info_sh_name_code(symbol="科创板")),
                ("szse", "SZSE", "MAIN_OR_CHINEXT", lambda: ak.stock_info_sz_name_code(symbol="A股列表")),
                ("bse", "BSE", "BSE", ak.stock_info_bj_name_code)]
        restricted_exchanges = set()
        for source, exchange, board, fetch in jobs:
            if exchange in restricted_exchanges:
                sources.append({"source": source, "exchange": exchange, "status": "skipped_after_restriction"})
                continue
            try:
                if replay_sources:
                    snapshots = list((root / "data" / "market" / "sources" / source).glob("*.csv"))
                    if not snapshots:
                        raise FileNotFoundError("No saved snapshot for this exchange source")
                    cached = max(snapshots, key=lambda path: path.stat().st_mtime)
                    frame = pd.read_csv(cached, dtype=str).fillna("")
                else:
                    with bounded_http():
                        frame = fetch()
                if frame.empty:
                    raise ValueError("Empty exchange list")
                snapshot, digest = _source_snapshot(root, source, frame)
                code_col, name_col, date_col = (("A股代码", "A股简称", "A股上市日期") if exchange == "SZSE"
                                               else ("证券代码", "证券简称", "上市日期"))
                added = 0
                for record in frame.fillna("").to_dict("records"):
                    symbol = str(record[code_col]).split(".")[0].zfill(6)
                    security_id = f"{exchange}:{symbol}"
                    parse_security_id(security_id)
                    ipo = pd.to_datetime(record.get(date_col, ""), errors="coerce")
                    incoming = {"security_id": security_id, "exchange": exchange, "symbol": symbol,
                                "name": str(record[name_col]), "ipo_date": ipo.strftime("%Y-%m-%d") if pd.notna(ipo) else "",
                                "out_date": "", "source_status": "1", "board": board,
                                "sources": source, "observed_at": now().isoformat(), "historical_code_mapping_verified": False}
                    incoming["source_board"] = str(record.get("板块", board))
                    if exchange == "SZSE":
                        incoming["board"] = "CHINEXT" if "创业" in incoming["source_board"] else "MAIN"
                    if security_id not in seed_ids:
                        possible = [prior_id for prior_id, prior_row in rows.items()
                                    if prior_id != security_id and prior_row["exchange"] == exchange
                                    and incoming["ipo_date"] and prior_row["ipo_date"] == incoming["ipo_date"]
                                    and prior_row.get("out_date")]
                        observations.append({"security_id": security_id, "name": incoming["name"],
                                             "reported_ipo_date": incoming["ipo_date"],
                                             "official_source_board": incoming["source_board"],
                                             "possible_prior_security_ids": ";".join(possible),
                                             "source_snapshot": snapshot, "mapping_verified": False,
                                             "note": "Same listing date is an observation only, not proof of identity or a code alias. Do not combine price histories automatically."})
                    if security_id not in rows:
                        rows[security_id] = incoming
                        added += 1
                    else:
                        old = rows[security_id]
                        old["sources"] = ";".join(sorted(set(str(old["sources"]).split(";")) | {source}))
                        old["name"] = incoming["name"]
                        if not old["ipo_date"]:
                            old["ipo_date"] = incoming["ipo_date"]
                result = {"source": source, "exchange": exchange, "status": "completed", "rows": len(frame),
                          "added": added, "snapshot": snapshot, "sha256": digest,
                          "mode": "saved_snapshot_replay" if replay_sources else "network_refresh"}
            except Exception as error:
                if isinstance(error, ProviderRestricted):
                    restricted_exchanges.add(exchange)
                result = {"source": source, "exchange": exchange, "status": "failed", "error": f"{type(error).__name__}: {error}"}
            sources.append(result)
            _log(root, "source_attempts", result)
    frame = pd.DataFrame(rows.values()).sort_values(["exchange", "symbol"]).reset_index(drop=True)
    _source_snapshot(root, "merged_master", frame)
    _csv(prior, frame)
    if refresh or replay_sources:
        _csv(root / "data" / "market" / "code_mapping_observations.csv", pd.DataFrame(observations))
    _json(root / "data" / "market" / "master_status.json", {"updated_at": now().isoformat(), "sources": sources,
          "rows": len(frame), "scope": "Reported listing intervals plus current exchange snapshots; historical completeness unverified"})
    return write_coverage(root)


def disk_guard(root: Path, minimum_gib: float = 20) -> None:
    free = shutil.disk_usage(Path(root)).free / 1024 ** 3
    if free < minimum_gib:
        raise OSError(f"Only {free:.2f} GiB free; require {minimum_gib:.2f} GiB before writing market data")


@contextmanager
def download_lock(root: Path):
    """An OS lock releases even if this process crashes; a stale filename is harmless."""
    path = Path(root) / "data" / "market" / "download.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def save_bars(frame: pd.DataFrame, security_id: str, source: dict, root: Path = PROJECT_ROOT) -> dict:
    root = Path(root)
    disk_guard(root)
    exchange, symbol = parse_security_id(security_id)
    frame = frame.copy()
    required = ["date", "open", "high", "low", "close", "volume"]
    if frame.empty or not set(required).issubset(frame):
        raise ValueError("Empty or incomplete price frame")
    frame["date"] = pd.to_datetime(frame.date, errors="raise")
    if frame.date.duplicated().any():
        raise ValueError("Duplicate dates in security data")
    frame["security_id"], frame["exchange"], frame["symbol"] = security_id, exchange, symbol
    frame = frame.sort_values("date").reset_index(drop=True)
    path = security_path(security_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.parquet")
    frame.to_parquet(temporary, index=False)
    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
    if path.exists():
        old_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if old_digest != digest:
            archive = root / "data" / "market" / "revisions" / old_digest / path.name
            archive.parent.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                shutil.copy2(path, archive)
            previous = _read(root / "data" / "market" / "manifest.json", {"files": {}}).get("files", {}).get(security_id)
            if previous and not archive.with_suffix(".json").exists():
                _json(archive.with_suffix(".json"), previous)
    temporary.replace(path)
    complete = all(c in frame and frame[c].notna().all() for c in EXECUTION_FIELDS)
    # Two different questions, and the report must not blur them:
    #
    # * whole-history completeness — every row of this security has all five
    #   fields. This is what ``execution.py:431`` asserts before a simulated
    #   portfolio run, so a False here is a real statement about that gate.
    # * latest-row completeness — the newest session has them. This is what
    #   ``research.data_quality`` reads to decide whether a *fresh candidate* is
    #   executable today, and it is the one that is normally True.
    #
    # Reporting only the first made the coverage file say 3 of 5482 when 5217
    # securities were in fact executable, because ``raw_preclose`` is blank on
    # every ex-dividend date in every source (measured: BaoStock leaves it empty
    # on all 24009 ex-dates across 3203 files while filling all 8.03M ordinary
    # sessions). History can never be complete, so that flag alone is not a
    # coverage measure.
    latest_rows = frame.loc[frame["date"] == frame["date"].max()]
    complete_latest = all(c in frame and latest_rows[c].notna().all() for c in EXECUTION_FIELDS)
    metadata = {"security_id": security_id, "exchange": exchange, "symbol": symbol, "path": str(path),
                "sha256": digest, "rows": len(frame), "start_date": frame.date.min().strftime("%Y-%m-%d"),
                "end_date": frame.date.max().strftime("%Y-%m-%d"), "execution_fields_complete": bool(complete),
                "execution_fields_complete_at_latest": bool(complete_latest),
                "missing_execution_fields": [c for c in EXECUTION_FIELDS if c not in frame or frame[c].isna().any()],
                "missing_execution_fields_at_latest": [c for c in EXECUTION_FIELDS
                                                      if c not in frame or latest_rows[c].isna().any()],
                "updated_at": now().isoformat(), "source": source}
    manifest_path = root / "data" / "market" / "manifest.json"
    manifest = _read(manifest_path, {"schema_version": 1, "files": {}})
    manifest["files"][security_id] = metadata
    _json(manifest_path, manifest)
    return metadata


def import_legacy(root: Path = PROJECT_ROOT) -> dict:
    """Only import unambiguous master identity and manifest-matching legacy files."""
    root = Path(root)
    inventory = load_inventory(root)
    manifest = _read(root / "data" / "manifest.json", {"files": {}})
    results = []
    for path in sorted((root / "data" / "raw").glob("*_daily.parquet")):
        symbol = path.stem.replace("_daily", "")
        identities = inventory.loc[inventory.symbol.eq(symbol)]
        security_id = identities.security_id.iloc[0] if len(identities) == 1 else None
        if not security_id:
            results.append({"symbol": symbol, "status": "identity_unverified"})
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entry = manifest.get("files", {}).get(symbol, {})
        if entry.get("sha256") != digest:
            results.append({"security_id": security_id, "status": "legacy_hash_unverified"})
            continue
        current = _read(root / "data" / "market" / "manifest.json", {"files": {}}).get("files", {}).get(security_id, {})
        if current.get("source", {}).get("legacy_sha256") == digest and security_path(security_id, root).exists():
            results.append({"security_id": security_id, "status": "cached"})
            continue
        frame = pd.read_parquet(path)
        if "symbol" not in frame or not frame.symbol.astype(str).str.zfill(6).eq(symbol).all():
            results.append({"security_id": security_id, "status": "legacy_identity_mismatch"})
            continue
        save_bars(frame, security_id, {"provider": "legacy_verified_import", "legacy_path": str(path),
                  "legacy_sha256": digest, "identity_basis": "unique qualified source-master stock code and matching file symbol"}, root)
        results.append({"security_id": security_id, "status": "imported"})
    _log(root, "import_runs", {"results": results})
    return write_coverage(root)


def _bs_query(security_id: str, start: str, end: str, adjust: str) -> pd.DataFrame:
    import baostock as bs
    fields = "date,open,high,low,close,preclose,volume,amount,adjustflag,turn,pctChg,tradestatus,isST"
    return normalize_daily_frame(result_frame(bs.query_history_k_data_plus(provider_code(security_id), fields,
         start_date=start, end_date=end, frequency="d", adjustflag="2" if adjust else "3")), parse_security_id(security_id)[1])


def _fetch_pair(security_id: str, start: str, end: str, provider: str, delay: float) -> pd.DataFrame:
    symbol = parse_security_id(security_id)[1]
    if provider == "baostock":
        adjusted = _bs_query(security_id, start, end, "qfq")
        time.sleep(delay)
        raw = _bs_query(security_id, start, end, "")
    elif provider == "eastmoney":
        import akshare as ak
        with bounded_http(20):
            adjusted = normalize_daily_frame(ak.stock_zh_a_hist(symbol=symbol, start_date=start.replace("-", ""), end_date=end.replace("-", ""), adjust="qfq", timeout=20), symbol)
            time.sleep(delay)
            raw = normalize_daily_frame(ak.stock_zh_a_hist(symbol=symbol, start_date=start.replace("-", ""), end_date=end.replace("-", ""), adjust="", timeout=20), symbol)
        # Public OHLC does not establish historical ST/suspension/reference prices.
        adjusted["tradestatus"], adjusted["is_st"] = np.nan, np.nan
    elif provider == "sina":
        from . import sina
        exchange = parse_security_id(security_id)[0]
        if not sina.supports(exchange):
            raise NotImplementedError(f"新浪没有 {exchange} 的行情序列")
        # Sina returns one unadjusted series plus a factor table, so both the
        # adjusted and the raw frame come from the same download; there is no
        # second request to reconcile and nothing to sleep between.
        pair = sina.fetch_pair(sina.provider_code(security_id, exchange))
        pair = pair[(pair["date"] >= pd.Timestamp(start)) & (pair["date"] <= pd.Timestamp(end))]
        if pair.empty:
            # The listing window and the requested window do not intersect —
            # delisted before ``start``. This is a fact about the code, and it
            # must not spend the run's failure budget: three of these at the head
            # of the SSE queue aborted a 20-symbol batch before a single servable
            # symbol ran, the same shape as the BaoStock BSE block.
            raise sina.SeriesUnavailable(
                f"新浪在 {start}–{end} 区间内没有 {security_id} 的行情（该代码在此区间未交易）")
        pair = sina.derive_reference_price(pair)
        pair["tradestatus"] = 1.0
        raw = normalize_daily_frame(pair[["date", "open", "high", "low", "close",
                                          "volume", "preclose", "tradestatus"]], symbol)
        adjusted = normalize_daily_frame(pair[["date", "adj_open", "adj_high", "adj_low",
                                              "adj_close", "volume"]]
                                         .rename(columns={f"adj_{c}": c for c in PRICES}), symbol)
        adjusted["preclose"] = raw["preclose"].values if len(raw) == len(adjusted) else np.nan
        # The kline endpoint publishes no ST flag at all, and a current name
        # cannot stand in for a history: 600003 is still recorded as "ST东北高"
        # although it delisted in 2010. This function has no inventory to read a
        # name from anyway, so ``is_st`` stays unknown here and
        # ``scripts/backfill_sina.py`` — which does — labels the newest session
        # only, the row ``research._candidate_scores`` actually reads.
        adjusted["is_st"] = np.nan
        adjusted["tradestatus"] = 1.0
    else:
        raise ValueError("Unknown provider")
    cols = [c for c in PRICES if c in raw]
    merged = adjusted.merge(raw[["date", *cols]].rename(columns={c: f"raw_{c}" for c in cols}),
                            on="date", how="left", validate="one_to_one")
    # Keep one schema across providers. The Sina branch's temporary columns
    # (``factor``, ``adj_*``) would otherwise be written to parquet, so a symbol
    # fetched one way carried five columns a symbol fetched another way did not —
    # 75 of 89 files diverged before this was noticed.
    keep = ["date", "open", "high", "low", "close", "volume", "preclose", "amount", "turnover",
            "pct_change_reported", "tradestatus", "is_st", "adjustflag",
            "raw_open", "raw_high", "raw_low", "raw_close", "raw_preclose"]
    return merged[[c for c in keep if c in merged]]


def merge_incremental(old: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Require matching overlapping raw/adjusted prices; factor/revision changes force full refresh."""
    common = old.merge(fresh, on="date", suffixes=("_old", "_new"))
    if common.empty:
        raise ValueError("No overlap; full history refresh required")
    for field in ("open", "high", "low", "close", "raw_open", "raw_close", "raw_preclose"):
        a, b = f"{field}_old", f"{field}_new"
        if a in common and b in common:
            left, right = pd.to_numeric(common[a], errors="coerce"), pd.to_numeric(common[b], errors="coerce")
            # A value only one side knows is not a revision. ``raw_preclose`` is
            # structurally unknown for the first row of a fresh window — nothing
            # precedes it — while the stored file has it, and treating that as
            # "changed" forced a full refresh on every incremental run.
            both = left.notna() & right.notna()
            if not np.allclose(left[both], right[both], rtol=1e-6, atol=1e-6):
                raise ValueError(f"Overlap {field} changed (adjustment or provider revision); full refresh required")
            # ...but "no comparable rows" must not pass as "no disagreement".
            if not both.any():
                raise ValueError(f"Overlap {field} has no day known by both sides; full refresh required")
    return pd.concat([old, fresh], ignore_index=True).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def fetch_market(root: Path = PROJECT_ROOT, *, symbols: list[str] | None = None, max_symbols: int = 20,
                 start: str = "2015-01-01", end: str | None = None, provider: str = "baostock",
                 dry_run: bool = False, delay: float = 1.0, retries: int = 1, max_failures: int = 3) -> dict:
    root = Path(root)
    if not 1 <= max_symbols <= 5000 or not 0 <= retries <= 1 or delay < .2:
        raise ValueError("max_symbols must be 1..5000, retries 0..1, delay at least 0.2 seconds")
    clock = now()
    completed = clock.date() - (timedelta(days=1) if clock.hour < 16 else timedelta(0))
    end = min(pd.Timestamp(end or completed), pd.Timestamp(completed)).strftime("%Y-%m-%d")
    start = pd.Timestamp(start).strftime("%Y-%m-%d")
    inventory = load_inventory(root)
    if symbols:
        for security_id in symbols:
            parse_security_id(security_id)
        selected = inventory.loc[inventory.security_id.isin(symbols)].copy()
        if set(symbols) - set(selected.security_id):
            raise ValueError("Requested IDs missing from source inventory")
    else:
        # Current listing snapshots are not applied as a historical survivor filter.
        selected = inventory.copy()
    old_manifest = _read(root / "data" / "market" / "manifest.json", {"files": {}})["files"]
    queue = []
    for row in selected.to_dict("records"):
        limit = min(pd.Timestamp(end), pd.Timestamp(row["out_date"])) if row.get("out_date") else pd.Timestamp(end)
        metadata = old_manifest.get(row["security_id"], {})
        if metadata and pd.Timestamp(metadata["end_date"]) >= limit:
            continue
        if pd.Timestamp(row["ipo_date"] or start) > limit:
            continue
        queue.append(row)
    # Work the exchanges the provider actually serves before the ones it cannot.
    # The queue used to be alphabetical by exchange, which put all 353 BSE names
    # first — and BaoStock serves none of them. With ``max_symbols`` capping the
    # batch, a run could spend its whole budget on symbols that can never succeed
    # and never reach the 5,564 that can. Sorted here rather than in
    # ``build_master`` so the inventory itself keeps its neutral order.
    queue.sort(key=lambda row: (row["exchange"] == "BSE", row["exchange"], row["symbol"]))
    queue = queue[:max_symbols]
    if dry_run:
        return {"status": "dry_run", "queued": len(queue), "security_ids": [x["security_id"] for x in queue],
                "provider": provider, "start": start, "end": end, "downloaded": 0}
    disk_guard(root)
    trading_calendar = None
    if provider == "sina":
        from .research import calendar_dates
        trading_calendar = calendar_dates()
        if len(trading_calendar) == 0:
            raise ValueError("sina fetch needs data/calendar.csv to tell a halt from a listing gap")
    results, failures, unsupported, source_error = [], [], [], None
    with download_lock(root):
        logged = False
        try:
            if provider == "baostock" and queue:
                _login_or_raise(baostock_login())
                logged = True
                _configure_socket_timeout(20)
            for index, row in enumerate(queue, 1):
                security_id = row["security_id"]
                print(f"[market {index}/{len(queue)}] {security_id}", flush=True)
                disk_guard(root)
                metadata = old_manifest.get(security_id)
                desired_start = max(pd.Timestamp(start), pd.Timestamp(row["ipo_date"] or start)).strftime("%Y-%m-%d")
                desired_end = min(pd.Timestamp(end), pd.Timestamp(row["out_date"] or end)).strftime("%Y-%m-%d")
                request_start = desired_start
                old = None
                if metadata and security_path(security_id, root).exists():
                    old = load_security_bars(security_id, root)
                    request_start = max(pd.Timestamp(desired_start), old.date.max() - pd.Timedelta(days=21)).strftime("%Y-%m-%d")
                for attempt in range(retries + 1):
                    try:
                        fresh = _fetch_pair(security_id, request_start, desired_end, provider, delay)
                        mode = "initial_full"
                        if old is not None:
                            try:
                                fresh = merge_incremental(old, fresh)
                                mode = "incremental_overlap_verified"
                            except ValueError:
                                time.sleep(delay)
                                fresh = _fetch_pair(security_id, desired_start, desired_end, provider, delay)
                                mode = "full_refresh_after_adjustment_or_revision"
                        if provider == "sina":
                            # After normalisation, before saving: a halted session
                            # has no close, so ``normalize_daily_frame`` would drop
                            # the row a provider-level fill had just created.
                            from . import sina as sina_source
                            fresh = sina_source.restore_suspended_days(
                                fresh, trading_calendar, ipo_date=row["ipo_date"] or None,
                                out_date=row["out_date"] or None)
                        saved = save_bars(fresh, security_id, {"provider": provider, "mode": mode,
                                          "request_start": desired_start, "request_end": desired_end,
                                          "downloaded_at": now().isoformat()}, root)
                        result = {"security_id": security_id, "status": "completed", "rows": saved["rows"], "mode": mode}
                        results.append(result)
                        _log(root, "fetch_attempts", result)
                        break
                    except Exception as error:
                        # A symbol the provider does not serve is a result, not a
                        # run failure. Counting it would let the BSE block stop a
                        # run that has not yet reached the exchanges that work.
                        level = "unsupported" if is_symbol_level_failure(error) else "failed"
                        result = {"security_id": security_id, "status": level, "attempt": attempt + 1,
                                  "provider": provider, "error": f"{type(error).__name__}: {error}"}
                        _log(root, "fetch_attempts", result)
                        if isinstance(error, ProviderRestricted) or "10001011" in str(error):
                            failures.append(result)
                            raise ProviderRestricted(str(error))
                        if level == "unsupported":
                            unsupported.append(result)
                            break
                        if attempt == retries:
                            failures.append(result)
                        else:
                            if provider == "baostock":
                                _close_baostock_session()
                                logged = False
                                time.sleep(delay)
                                _login_or_raise(baostock_login())
                                logged = True
                                _configure_socket_timeout(20)
                            time.sleep(delay)
                write_coverage(root, verify_hashes=False)
                if len(failures) >= max_failures:
                    break
                time.sleep(delay)
        except ProviderBlocked as blocked:
            # Distinguish "the provider blocked this account" from "the network
            # dropped". The first will refuse every later run identically; the
            # second is worth retrying tomorrow. Both stop the batch, but only
            # one of them means somebody has to change the data source.
            source_error = f"ProviderBlocked: {blocked}"
            _log(root, "fetch_attempts", {"status": "provider_blocked", "provider": provider,
                                          "error": source_error})
        except Exception as error:
            source_error = f"{type(error).__name__}: {error}"
            _log(root, "fetch_attempts", {"status": "source_stopped", "provider": provider,
                                          "error": source_error})
        finally:
            if logged:
                _close_baostock_session()
    report = write_coverage(root)
    report["last_fetch"] = {"at": now().isoformat(), "provider": provider, "queued": len(queue),
                            "completed": len(results), "failed": len(failures),
                            "unsupported": len(unsupported), "results": results,
                            "failures": failures, "unsupported_symbols": unsupported,
                            "source_error": source_error}
    _json(root / "outputs" / "market" / "coverage.json", report)
    return report


def write_coverage(root: Path = PROJECT_ROOT, *, verify_hashes: bool = True) -> dict:
    root = Path(root)
    inventory = load_inventory(root)
    manifest = _read(root / "data" / "market" / "manifest.json", {"files": {}})
    securities, failures = [], []
    for security_id, metadata in manifest["files"].items():
        path = security_path(security_id, root)
        if not path.is_file() or (verify_hashes and hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]):
            failures.append({"security_id": security_id, "error": "missing file or hash mismatch"})
            continue
        securities.append(metadata)
    attempts_path = root / "data" / "market" / "fetch_attempts.jsonl"
    provider_failures = []
    if attempts_path.exists():
        for line in attempts_path.read_text(encoding="utf-8").splitlines():
            attempt = json.loads(line)
            if attempt.get("status") in ("failed", "source_stopped"):
                provider_failures.append(attempt)
        failures.extend({"kind": "provider_attempt", **record} for record in provider_failures[-50:])
    available = {entry["security_id"] for entry in securities}
    missing = inventory.loc[~inventory.security_id.isin(available)]
    _csv(root / "outputs" / "market" / "missing_securities.csv", missing)
    by_exchange = []
    for exchange in EXCHANGES:
        existing = [entry for entry in securities if entry["exchange"] == exchange]
        by_exchange.append({"exchange": exchange, "inventory_count": int(inventory.exchange.eq(exchange).sum()),
                            "available_count": len(existing), "rows": sum(x["rows"] for x in existing),
                            "execution_complete_count": sum(x["execution_fields_complete"] for x in existing),
                            "execution_complete_at_latest_count": sum(
                                x.get("execution_fields_complete_at_latest", False) for x in existing)})
    report = {"schema_version": 1, "status": "partial_coverage", "as_of": now().isoformat(),
              "inventory_count": len(inventory), "available_count": len(securities),
              # Whole-history completeness — the portfolio-simulation gate. Never
              # True in practice: ex-dividend dates carry no reference price in any
              # vendor. Read ``execution_complete_at_latest_count`` to answer
              # "how many securities could be traded on the newest session".
              "execution_complete_count": sum(x["execution_fields_complete"] for x in securities),
              "execution_complete_at_latest_count": sum(
                  x.get("execution_fields_complete_at_latest", False) for x in securities),
              "rows": sum(x["rows"] for x in securities), "by_exchange": by_exchange, "securities": securities,
              "failures": failures, "provider_failure_attempts_total": len(provider_failures),
              "hash_audit": "all_available_files_checked" if verify_hashes else "progress_snapshot; readers verify file hashes",
              "source_status": _read(root / "data" / "market" / "master_status.json", {}),
              "missing_securities_path": str(root / "outputs" / "market" / "missing_securities.csv"),
              "full_market_verified": False,
              "limitations": ["Reported listing intervals and current exchange lists are not independently verified daily historical membership.",
                              "Code migration mapping and terminal delisting/merger settlement remain unverified.",
                              "File presence and raw-price completeness do not prove executable orders or full date coverage.",
                              "Eastmoney public prices do not provide verified historical ST/suspension/reference-price fields; these remain unknown.",
                              "Current downloads and provider revisions cannot be represented as information captured in the historical past."]}
    _json(root / "outputs" / "market" / "coverage.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    master = commands.add_parser("master", help="Build independent market master; optionally add current exchange lists")
    master.add_argument("--refresh", action="store_true")
    master.add_argument("--cached-exchanges", action="store_true", help="Replay already captured exchange lists without another network request")
    commands.add_parser("import-legacy", help="Read-only verified import of phase-one files")
    commands.add_parser("status", help="Audit partition hashes and coverage")
    fetch = commands.add_parser("fetch", help="Sequential bounded/resumable price update")
    fetch.add_argument("--symbols", help="Comma-separated qualified IDs, e.g. SSE:600000,BSE:920002")
    fetch.add_argument("--max-symbols", "--limit", type=int, default=20)
    fetch.add_argument("--start", default="2015-01-01")
    fetch.add_argument("--end")
    fetch.add_argument("--provider", choices=("baostock", "eastmoney", "sina"), default="baostock")
    fetch.add_argument("--dry-run", action="store_true")
    fetch.add_argument("--retries", type=int, default=1)
    fetch.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()
    if args.command == "master":
        report = build_master(refresh=args.refresh, replay_sources=args.cached_exchanges)
    elif args.command == "import-legacy":
        report = import_legacy()
    elif args.command == "status":
        report = write_coverage()
    else:
        report = fetch_market(symbols=args.symbols.split(",") if args.symbols else None, max_symbols=args.max_symbols,
                              start=args.start, end=args.end, provider=args.provider, dry_run=args.dry_run,
                              retries=args.retries, delay=args.delay)
    print(json.dumps({key: value for key, value in report.items() if key not in {"securities", "source_status"}}, ensure_ascii=False, indent=2))
    if args.command == "fetch" and not args.dry_run:
        run = report.get("last_fetch", {})
        if run.get("queued", 0) and not run.get("completed", 0) and (run.get("failed", 0) or run.get("source_error")):
            raise SystemExit(2)


if __name__ == "__main__":
    main()
