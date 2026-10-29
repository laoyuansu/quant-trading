from __future__ import annotations

import hashlib
import json
import shutil
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import akshare as ak
import baostock as bs
import baostock.common.context as bs_context
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
_COLUMN_NAMES = {
    "日期": "date", "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
    "成交量": "volume", "成交额": "amount", "换手率": "turnover", "turn": "turnover",
    "涨跌幅": "pct_change_reported", "pctChg": "pct_change_reported", "isST": "is_st",
}
_NUMERIC_COLUMNS = ("open", "high", "low", "close", "preclose", "volume", "amount", "turnover",
                    "pct_change_reported", "tradestatus", "is_st", "adjustflag")
_REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


#: Columns written for provenance that say *when we fetched*, not *what we got*.
#: They belong in the file — ``research.step_entry_checks`` reads
#: ``downloaded_at`` as the quote's ``available_at`` and refuses a quote that
#: became available after the check, which is a fail-open guard against reading
#: the future — but they must not decide content identity. A snapshot keyed on
#: them archives every download, because no two runs share a timestamp.
_PROVENANCE_COLUMNS = ("downloaded_at",)


def _content_digest(frame: pd.DataFrame) -> str:
    """Hash of the observable data in ``frame``, excluding provenance stamps.

    ``_fingerprint`` in ``research`` already sets the same precedent by ignoring
    ``downloaded_at`` when deciding whether the data changed. The snapshot
    archive needs it for a harder reason: ``_save_daily`` archived
    unconditionally, so re-requesting the same range produced a new directory
    every time. At 66 files that reached 109 MiB — 5.7 copies each — and a
    full-market daily refresh would add ~1.4 GiB a day against a plan that
    forbids deleting old snapshots to reclaim space.

    Arrow's own serialisation is used so the digest is stable across process
    runs; ``hash()`` and pickle are not.
    """
    import pyarrow as pa
    table = pa.Table.from_pandas(frame.drop(columns=list(_PROVENANCE_COLUMNS), errors="ignore"),
                                 preserve_index=False)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def _archive_if_changed(path: Path, frame: pd.DataFrame) -> str | None:
    """Copy the file at ``path`` to the snapshot store unless it is unchanged.

    Returns the archived relative path, or ``None`` when ``frame`` carries the
    same data the stored file already has. The archive directory keeps its
    file-hash name: that name is what ``manifest.json`` records as
    ``previous_snapshot`` and what the replacement test reads back, so changing
    the key would break both.

    The comparison is against ``frame`` rather than against the file's own
    bytes on purpose. Downstream reads the parquet, not a normalised view of
    it, so a file whose data matches but whose dtype or column order drifted is
    a change worth keeping. Only the provenance stamp is forgiven.
    """
    if not path.exists():
        return None
    try:
        existing = pd.read_parquet(path)
    except Exception:  # noqa: BLE001 - an unreadable file is not "unchanged"
        existing = None
    if existing is not None and _content_digest(existing) == _content_digest(frame):
        return None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    archive = path.parent.parent / "snapshots" / digest / path.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copy2(path, archive)
    return str(archive.relative_to(path.parent.parent))


class _GuardedSocket:
    """Bound each SDK request and detect EOF that the SDK's receive loop misses."""
    def __init__(self, connection, seconds: float):
        self.connection = connection
        self.seconds = seconds
        self.deadline = time.monotonic() + seconds

    def settimeout(self, seconds: float) -> None:
        self.seconds = seconds
        self.connection.settimeout(seconds)

    def send(self, value):
        self.deadline = time.monotonic() + self.seconds
        return self.connection.send(value)

    def recv(self, size):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("BaoStock request exceeded its time limit")
        self.connection.settimeout(remaining)
        value = self.connection.recv(size)
        if not value:
            raise ConnectionError("BaoStock closed the connection before a complete response")
        return value

    def close(self):
        return self.connection.close()


def _configure_socket_timeout(seconds: float = 45.0) -> None:
    connection = getattr(bs_context, "default_socket", None)
    if connection is not None:
        if not isinstance(connection, _GuardedSocket):
            connection = _GuardedSocket(connection, seconds)
            bs_context.default_socket = connection
        connection.settimeout(seconds)


#: BaoStock login codes that will not clear on their own.
#:
#: ``10001011`` is ``BSERR_BLACKLIST_USER`` — the provider blocked this
#: account/IP. ``10001002`` and ``10001006`` are a wrong password and missing
#: entitlement. Retrying any of them is pure waiting: the next attempt fails
#: identically, and each one is another login the provider logs.
#:
#: This distinction matters because the failure surfaces as an ordinary
#: ``ConnectionError``, which reads like "the network is down" and invites a
#: retry loop. Measured 2026-10-29: a concurrency probe issued ~60 logins, the
#: account landed on the blacklist, and every subsequent run — including the
#: unit tests — failed with the same code for over half an hour while looking
#: like a transient outage.
PERMANENT_LOGIN_ERRORS = {
    "10001011": "黑名单用户（服务商封锁了该账号或 IP）",
    "10001002": "用户名或密码错误",
    "10001006": "用户权限不足",
}


class ProviderBlocked(ConnectionError):
    """The provider refused this account, and will keep refusing it.

    Raised instead of a bare ``ConnectionError`` so callers can stop the whole
    run and say why, rather than retrying a wall.
    """


#: Where a registered BaoStock account is read from, when one is configured.
#:
#: ``bs.login()`` defaults to ``user_id="anonymous"``, which is shared by every
#: caller of the free endpoint. A blacklist applied to that account therefore
#: hits everyone: measured 2026-10-29, the anonymous account was blacklisted and
#: stayed blocked from both a domestic and an overseas exit IP, because the
#: provider bans the *account*, not the address.
#:
#: The file is read instead of an environment variable so the credential stays
#: on this machine and out of shell history, process listings and command
#: echoes. It lives under ``_tmp/`` which is git-ignored along with the rest of
#: the scratch directory.
ACCOUNT_FILE = PROJECT_ROOT / "_tmp" / "baostock_account.txt"


def baostock_credentials() -> dict:
    """Keyword arguments for ``bs.login()``, from the account file if present.

    An absent or incomplete file means "use the SDK default", so an unconfigured
    checkout keeps working exactly as before this existed.
    """
    if not ACCOUNT_FILE.exists():
        return {}
    values = {}
    for line in ACCOUNT_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    user, password = values.get("user_id"), values.get("password")
    if not user or not password:
        return {}
    return {"user_id": user, "password": password}


#: How long ``bs.login`` may spend before the attempt is called a dead source.
#: BaoStock's own ``socketutil.connect`` calls ``socket.connect(addr)`` with no
#: timeout, so it waits out the operating system's SYN retries — minutes, not
#: seconds — and the caller never reaches the error-code check in
#: :func:`_login_or_raise` that knows the account is blacklisted. Measured
#: 2026-10-29: a daily run sat 23 minutes on a blacklisted account with no
#: output and no data written, which from the outside is indistinguishable from
#: a slow download.
LOGIN_TIMEOUT_SECONDS = 20.0


def _default_socket():
    """BaoStock's module-level socket once a login attempt has created it."""
    return getattr(bs_context, "default_socket", None)


def baostock_login():
    """Log in with the configured account, falling back to the anonymous one.

    The whole attempt runs under a socket default timeout. BaoStock's
    ``socketutil.connect`` calls ``socket.connect(addr)`` with no timeout and
    swallows the failure with a bare ``print``, so an unreachable or
    blacklisting endpoint leaves the caller on a dead socket instead of
    returning the error code that names the cause. Measured 2026-10-29: a daily
    run sat 23 minutes on a blacklisted account, wrote nothing, and printed
    nothing — indistinguishable from a slow download.

    Restoring the previous default afterwards matters: this is process-wide
    state, and leaving a 20s cap in place would silently shorten every later
    read.
    """
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(LOGIN_TIMEOUT_SECONDS)
    try:
        return bs.login(**baostock_credentials())
    except OSError as error:
        # A timed-out connect surfaces here as a plain OSError; naming the
        # cause keeps it distinguishable from a wrong password.
        raise ConnectionError(
            f"BaoStock 登录在 {LOGIN_TIMEOUT_SECONDS:.0f}s 内没有响应（连接超时，不是账号被拒）：{error}"
        ) from error
    finally:
        socket.setdefaulttimeout(previous)


def _login_or_raise(login) -> None:
    if login.error_code == "0":
        return
    reason = PERMANENT_LOGIN_ERRORS.get(str(login.error_code))
    if reason is not None:
        raise ProviderBlocked(
            f"BaoStock 拒绝登录（{login.error_code} {reason}）。这不是网络抖动，重试不会恢复；"
            f"需要换账号或换数据源后再跑。服务商原文：{login.error_msg}")
    raise ConnectionError(f"BaoStock login failed: {login.error_code} {login.error_msg}")


def _close_baostock_session() -> None:
    connection = getattr(bs_context, "default_socket", None)
    try:
        if connection is not None:
            connection.settimeout(3.0)
        bs.logout()
    finally:
        if connection is not None:
            connection.close()
            bs_context.default_socket = None


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.name in {"manifest.json", "universe.json"}:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        archive = path.parent / "snapshots" / "metadata" / digest / path.name
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            shutil.copy2(path, archive)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalize_symbol(symbol: str) -> str:
    value = str(symbol).strip().split(".")[-1]
    if not value.isdigit() or len(value) > 6:
        raise ValueError(f"Invalid A-share symbol: {symbol!r}")
    return value.zfill(6)


def normalize_daily_frame(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if frame.empty:
        raise ValueError(f"No daily rows returned for {symbol}")
    result = frame.rename(columns={c: _COLUMN_NAMES[c] for c in frame if c in _COLUMN_NAMES}).copy()
    missing = [c for c in _REQUIRED_COLUMNS if c not in result]
    if missing:
        raise ValueError(f"Market data for {symbol} is missing columns: {missing}")
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    for column in _NUMERIC_COLUMNS:
        if column in result:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    result["symbol"] = normalize_symbol(symbol)
    result = result.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates(["symbol", "date"], keep="last")
    keep = ["symbol", "date", "open", "high", "low", "close", "volume"]
    keep.extend(c for c in _NUMERIC_COLUMNS if c not in keep and c in result)
    return result[keep].reset_index(drop=True)


def _baostock_code(symbol: str) -> str:
    """BaoStock provider code (``sh.``/``sz.``/``bj.``) for an A-share symbol.

    History: an earlier version routed every leading 9 to Shanghai, which sent
    the Beijing exchange's 920xxx family (the segment that replaced the old
    8xxxxx BSE codes) to ``sh.920001``. The correct prefix would be ``bj``,
    but BaoStock has no Beijing exchange at all: every ``bj.*`` request,
    8xxxxx included, comes back as ``10004011 股票代码未识别sh或sz``. Routing
    920 to ``sh`` turned a definitive "this provider cannot serve this code"
    into what looks like a transient network error, so it now raises here
    instead of issuing a request that can never succeed. ``900xxx`` (Shanghai
    B shares) is a genuine ``sh`` code and is unaffected.
    """
    if symbol.startswith("920"):
        raise NotImplementedError(
            f"baostock 不支持北交所代码 {symbol}：920 是北交所代码族（原 8 开头代码的迁移段），"
            "而 baostock 只识别 sh/sz 前缀，对 bj.* 一律返回 10004011 股票代码未识别sh或sz。"
            "北交所行情需要换用支持该市场的数据源。"
        )
    if symbol.startswith(("5", "6", "9")):
        exchange = "sh"
    elif symbol.startswith(("0", "1", "2", "3")):
        exchange = "sz"
    elif symbol.startswith(("4", "8")):
        exchange = "bj"
    else:
        raise ValueError(f"Cannot infer exchange for BaoStock symbol {symbol}")
    return f"{exchange}.{symbol}"


def result_frame(result) -> pd.DataFrame:
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock query failed: {result.error_code} {result.error_msg}")
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock pagination failed: {result.error_code} {result.error_msg}")
    # SDK next() may return False after a transport failure without changing
    # error_code. A still-full final page means its completion is unverified.
    if result.data and len(result.data) == int(result.per_page_count):
        raise ConnectionError("BaoStock pagination stopped at a full page; response completeness is unknown")
    return pd.DataFrame(rows, columns=result.fields)


def _query_baostock_daily(symbol: str, start_date: str, end_date: str, adjust: str) -> pd.DataFrame:
    flags = {"hfq": "1", "qfq": "2", "": "3"}
    if adjust not in flags:
        raise ValueError("BaoStock adjust must be 'qfq', 'hfq', or an empty string.")
    code = _baostock_code(symbol)
    fields = "date,open,high,low,close,preclose,volume,amount,adjustflag,turn,pctChg,tradestatus,isST"
    start = pd.to_datetime(start_date).strftime("%Y-%m-%d")
    end = pd.to_datetime(end_date).strftime("%Y-%m-%d")
    frame = result_frame(bs.query_history_k_data_plus(code, fields, start_date=start, end_date=end, frequency="d", adjustflag=flags[adjust]))
    if frame.empty:
        raise ValueError(f"BaoStock returned no daily rows for {symbol}")
    return frame


def _baostock_daily_frame(symbol: str, start_date: str, end_date: str, adjust: str) -> pd.DataFrame:
    _login_or_raise(baostock_login())
    _configure_socket_timeout()
    try:
        return _query_baostock_daily(symbol, start_date, end_date, adjust)
    finally:
        _close_baostock_session()


def _register_file(path: Path, metadata: dict) -> None:
    manifest_path = path.parent.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"schema_version": 2, "files": {}, "failures": []}
    manifest.setdefault("files", {})[path.stem.replace("_daily", "")] = metadata
    manifest["updated_at"] = _utc_now()
    manifest["pricing_note"] = "OHLC are adjusted feature prices; raw_* are unadjusted execution/display prices."
    _write_json(manifest_path, manifest)


def _merge_with_stored(path: Path, fresh: pd.DataFrame) -> pd.DataFrame:
    """Stack ``fresh`` on top of what is already stored, newest value winning.

    Until this existed, a short-window download *replaced* the file: asking for
    two days after storing eight years left two rows. Nothing raised, and the
    loss was only visible by counting rows. Merging is what makes an incremental
    refresh safe to run.

    Dates present in both are taken from ``fresh`` — a re-fetch of the last
    stored session is exactly how a provider revision would show up. Dates only
    in ``stored`` survive, which is the whole point.

    Provenance columns are per-row on purpose: an old row keeps the timestamp of
    the run that actually fetched it, so ``available_at`` stays truthful about
    when that observation became knowable.

    A merge across adjustment modes would splice two different price scales into
    one series and leave a step at the join that no later check would question,
    so a mismatch replaces the file instead. Replacing loses history, but it
    loses it loudly — the row count drops — rather than silently producing a
    series whose early rows are on another scale.
    """
    try:
        stored = pd.read_parquet(path)
    except Exception:  # noqa: BLE001 - unreadable stored file cannot be merged
        return fresh
    if "date" not in stored or "date" not in fresh:
        return fresh
    stored_adjust = set(stored.get("adjust", pd.Series(dtype=object)).dropna().unique())
    fresh_adjust = set(fresh.get("adjust", pd.Series(dtype=object)).dropna().unique())
    if stored_adjust and fresh_adjust and not stored_adjust & fresh_adjust:
        return fresh
    stored["date"] = pd.to_datetime(stored["date"], errors="coerce")
    fresh = fresh.copy()
    fresh["date"] = pd.to_datetime(fresh["date"], errors="coerce")
    # Union of columns: a schema addition must not silently drop the old rows,
    # and a schema that lost a column must not resurrect stale values under it.
    columns = list(dict.fromkeys([*stored.columns, *fresh.columns]))
    merged = pd.concat([stored.reindex(columns=columns), fresh.reindex(columns=columns)],
                       ignore_index=True)
    merged = merged.dropna(subset=["date"])
    merged = (merged.drop_duplicates(subset=["symbol", "date"], keep="last")
                    .sort_values(["symbol", "date"]).reset_index(drop=True))
    return merged


def _adjust_factor_at(path: Path, date: pd.Timestamp) -> float | None:
    """The qfq/raw ratio at one stored session, or ``None`` when it cannot be read."""
    if not path.exists():
        return None
    try:
        stored = pd.read_parquet(path)
    except Exception:  # noqa: BLE001
        return None
    if not {"date", "close", "raw_close"} <= set(stored.columns):
        return None
    stored = stored.assign(date=pd.to_datetime(stored["date"], errors="coerce"))
    row = stored.loc[stored["date"] == date].dropna(subset=["close", "raw_close"])
    if row.empty:
        return None
    ratio_row = row.iloc[-1]
    if abs(float(ratio_row["raw_close"])) < 1e-9:
        return None
    return float(ratio_row["close"]) / float(ratio_row["raw_close"])


def _anchor_moved(path: Path, fresh: pd.DataFrame, tolerance: float = 1e-6) -> bool:
    """Has the provider re-based history since this file was stored?

    BaoStock's forward adjustment is anchored at the newest price — measured, not
    inferred: the last row's ``close`` equals its unadjusted price to nine
    decimals in all 66 stored files, and across 002594's 2025-07-29 3-for-1 split
    the ``qfq / raw`` ratio steps by 3.0358 exactly at the ex-date. A corporate
    action therefore rescales *every earlier row*, and appending a freshly
    fetched fragment to a stored file would splice two price scales together —
    a seam that looks like ordinary volatility to every downstream check.

    The overlap row is the only date that can answer this. An incremental request
    starts *at* the last stored session, so that date is fetched again; if its
    ratio to the raw price no longer matches what is on disk, the anchor moved
    between the two downloads, and every stored row is now on the old scale.

    Comparing the two files' newest rows would prove nothing: both are anchored
    at their own final price, so both read exactly 1.0.
    """
    if fresh.empty or not {"date", "close", "raw_close"} <= set(fresh.columns):
        return False
    fresh = fresh.assign(date=pd.to_datetime(fresh["date"], errors="coerce"))
    overlap = fresh.dropna(subset=["date", "close", "raw_close"]).sort_values("date")
    if overlap.empty:
        return False
    stored_ratio = _adjust_factor_at(path, overlap["date"].iloc[0])
    if stored_ratio is None:
        return False
    newest = overlap.iloc[0]
    if abs(float(newest["raw_close"])) < 1e-9:
        return False
    return abs(float(newest["close"]) / float(newest["raw_close"]) - stored_ratio) > tolerance


def _last_stored_date(path: Path) -> str | None:
    """Newest session already on disk, or ``None`` when there is nothing to extend."""
    if not path.exists():
        return None
    try:
        frame = pd.read_parquet(path, columns=["date"])
    except Exception:  # noqa: BLE001
        return None
    dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
    return None if dates.empty else str(dates.max().date())


#: Words that name a span rather than a date. They are recorded as written:
#: rewriting ``today`` into the day it ran would make two runs' manifests
#: disagree about what was asked for, when they asked for the same thing.
_RELATIVE_SPANS = {"today", "now"}


def _iso_date(value: str, keep_non_date: bool = False) -> str:
    """Render a date the same way whichever caller supplied it.

    ``config.toml`` writes ``20150101``; ``_download_daily_logged`` passes
    ``2015-01-01`` after normalizing through pandas. Recording both spellings in
    one manifest field means a consumer parsing ``request_start`` as a date has
    to try two formats, and comparing two files' spans can silently fail to
    match.
    """
    text = str(value).strip()
    if text.lower() in _RELATIVE_SPANS:
        return text if keep_non_date else pd.Timestamp.today().strftime("%Y-%m-%d")
    stamped = pd.to_datetime(text, errors="coerce")
    if pd.isna(stamped):
        if keep_non_date:
            return text
        raise ValueError(f"not a date: {value!r}")
    return stamped.strftime("%Y-%m-%d")


def _save_daily(frame: pd.DataFrame, symbol: str, provider: str, adjust: str, output_dir: Path, start_date: str, end_date: str,
                merge: bool = True, logical_start: str | None = None, fetch_mode: str = "full") -> Path:
    """Persist one symbol and record how the file came to hold what it holds.

    ``start_date`` is what the request asked for; ``logical_start`` is the span
    the *file* is meant to cover. They differ under an incremental refresh,
    which asks for a few days while the file still reaches back years.

    The manifest keeps ``request_start`` as the logical span, following the
    convention ``market_data.sync`` already uses, so it keeps answering "how far
    back does this file go?" rather than "how much did the last request fetch?".
    The actual window goes in ``requested_window_start`` and ``fetch_mode`` says
    which path wrote the file: ``full``, ``incremental``, or ``anchor_reset``
    when the adjustment anchor had moved and the whole span was re-fetched.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{symbol}_daily.parquet"
    downloaded_at = _utc_now()
    frame["provider"], frame["adjust"], frame["downloaded_at"] = provider, adjust or "none", downloaded_at
    if merge:
        frame = _merge_with_stored(path, frame)
    previous_snapshot = _archive_if_changed(path, frame)
    temporary = output_dir / f".{symbol}_daily.tmp.parquet"
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)
    invalid = frame[["open", "high", "low", "close"]].le(0).any(axis=1) | (frame["high"] < frame["low"])
    _register_file(path, {
        "path": str(path.relative_to(output_dir.parent)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "provider": provider, "adjust": adjust or "none", "downloaded_at": downloaded_at,
        # Normalized to ISO so the same field cannot appear as both ``20150101``
        # and ``2015-01-01`` depending on which path wrote the file; a reader
        # parsing these as dates would otherwise have to try two formats.
        "request_start": _iso_date(logical_start or start_date),
        "request_end": _iso_date(end_date, keep_non_date=True),
        "requested_window_start": _iso_date(start_date),
        "fetch_mode": fetch_mode,
        "rows": len(frame),
        "start": frame["date"].min().strftime("%Y-%m-%d"), "end": frame["date"].max().strftime("%Y-%m-%d"),
        "raw_price_rows": int(frame["raw_close"].notna().sum()) if "raw_close" in frame else 0,
        "status_rows": int(frame["tradestatus"].notna().sum()) if "tradestatus" in frame else 0,
        "invalid_ohlc_rows": int(invalid.sum()), "previous_snapshot": previous_snapshot,
    })
    return path


def _sina_daily(symbol: str, start_date: str, end_date: str, adjust: str) -> pd.DataFrame:
    """One symbol's daily bars from Sina, shaped like the BaoStock frame.

    Sina splits the job in two: ``getKLineData`` returns unadjusted OHLCV, and a
    separate ``qfq.js`` companion holds the adjustment factors. Adjusted price
    is ``raw / factor`` — see :mod:`quant_stock.sina` for the measurements that
    establish that direction and the step-function lookup.

    Three fields the BaoStock path fills cannot be produced here, and they are
    left absent rather than invented:

    * ``amount`` and ``turnover`` — Sina publishes neither for this endpoint.
      ``features`` falls back to ``close * volume`` and ``volume_ratio_20``
      respectively, which is a documented degradation, not a silent zero.
    * ``pct_change_reported`` — derivable from ``preclose``, but the vendor's
      own reported figure is what downstream code compares against, so writing
      a computed one under that name would misrepresent its provenance.
    * ``adjustflag`` — BaoStock's enumeration for the adjustment mode; Sina has
      no equivalent, and ``adjust`` already records the mode as a string.

    ``tradestatus`` is rebuilt from the trading calendar: Sina returns only
    sessions that traded, so a missing session inside the listing window is a
    halt. Measured across 62 symbols and 4095 missing sessions, every one was a
    halted day.
    """
    from . import sina
    from .research import calendar_dates

    if not sina.supports(sina.exchange_of(symbol)):
        raise NotImplementedError(
            f"新浪不支持北交所代码 {symbol}：bj 序列实测停在 2025-09-30，"
            "把 13 个月的缺口当成最新数据写进文件，比明确失败更糟。")

    provider_symbol = sina.provider_code(symbol, sina.exchange_of(symbol))
    pair = sina.fetch_pair(provider_symbol)
    # Derive the reference price *before* trimming to the requested window.
    # ``derive_reference_price`` is a shift over the frame, so it needs the
    # session before the window's first row. An incremental request starts at
    # the last stored session, which makes the window one row long — carrying
    # the previous close would find nothing to carry and every refreshed row
    # would silently lose ``raw_preclose``. Measured on 000002: the newest
    # session was written with NaN there although Sina reports it fine.
    pair = sina.derive_reference_price(pair)
    pair = pair[(pair["date"] >= pd.Timestamp(start_date))
                & (pair["date"] <= pd.Timestamp(end_date))].copy()
    if pair.empty:
        # Not a failure. An incremental request starts at the last stored
        # session; for a security that has since delisted, that leaves a window
        # running from its final trade to today, which is empty by definition.
        # Measured 2026-10-29: 000024 (delisted 2015-12-30), 000413 (2024-10-11)
        # and 000562 (2015-01-26) each raised here, and a 60-symbol run reported
        # them as three failures when the stored file was already complete to
        # the exact delisting date.
        #
        # ``NotImplementedError`` makes ``market_data.is_symbol_level_failure``
        # and ``download_many``'s caller treat it as "this source has nothing
        # for this code" rather than spending the run's failure budget.
        raise NotImplementedError(
            f"新浪在 {start_date}–{end_date} 区间内没有 {symbol} 的行情"
            f"（该代码在此区间未交易；若已退市，则本地文件通常已完整）")
    pair["tradestatus"] = 1.0

    frame = pd.DataFrame({
        "symbol": normalize_symbol(symbol),
        "date": pair["date"].values,
        "open": pair["adj_open"].values, "high": pair["adj_high"].values,
        "low": pair["adj_low"].values, "close": pair["adj_close"].values,
        "volume": pair["volume"].values,
        "preclose": pair["preclose"].values,
        "raw_open": pair["open"].values, "raw_high": pair["high"].values,
        "raw_low": pair["low"].values, "raw_close": pair["close"].values,
        "raw_preclose": pair["preclose"].values,
        "tradestatus": 1.0,
    })
    if not adjust:
        # Requested unadjusted: the adjusted columns are the raw ones, which is
        # what the BaoStock path does when ``adjust`` is empty.
        for column in ("open", "high", "low", "close"):
            frame[column] = frame[f"raw_{column}"]

    before = len(frame)
    frame = sina.restore_suspended_days(frame, calendar_dates())
    if len(frame) > before:
        # ``restore_suspended_days`` builds its halted rows from a fixed set of
        # Sina working columns and knows nothing about ``symbol`` or ``raw_*``.
        # Left alone, those rows carry NaN in ``symbol``, and ``_merge_with_stored``
        # sorts by ``["symbol", "date"]`` — pandas puts NaN last, so every
        # suspended session lands after the newest real bar and the file is no
        # longer in date order. Measured on 600000: 32 halted rows, all of them
        # ordered after 2026-10-28.
        #
        # A halted session has no trade, so its raw prices are genuinely absent;
        # only the identity columns must be filled.
        frame["symbol"] = normalize_symbol(symbol)
        frame["date"] = pd.to_datetime(frame["date"])
    # ``restore_suspended_days`` also carries Sina's working columns (``factor``,
    # ``adj_*``) because it was written for the market-data path. They are a
    # schema no other provider writes, so they cannot reach ``_save_daily``.
    keep = ["symbol", "date", "open", "high", "low", "close", "volume", "preclose",
            "raw_open", "raw_high", "raw_low", "raw_close", "raw_preclose", "tradestatus"]
    return (frame[[column for column in keep if column in frame]]
            .sort_values(["symbol", "date"]).reset_index(drop=True))


def _download_daily_logged(symbol: str, start_date: str, end_date: str, adjust: str, output_dir: Path,
                           full_start: str | None = None) -> Path:
    """Fetch one symbol and save it.

    ``full_start`` is the beginning of the stored history when ``start_date`` is
    only an incremental window. If the provider turns out to have re-based the
    series, the whole span is fetched again in this same session — the caller has
    already paid for the login, and a second short round trip is far cheaper than
    a file on two price scales.
    """
    path = output_dir / f"{symbol}_daily.parquet"
    cols = ["open", "high", "low", "close", "preclose"]

    def fetch(begin: str) -> pd.DataFrame:
        frame = normalize_daily_frame(_query_baostock_daily(symbol, begin, end_date, adjust), symbol)
        plain = (frame.copy() if not adjust
                 else normalize_daily_frame(_query_baostock_daily(symbol, begin, end_date, ""), symbol))
        present = [c for c in cols if c in plain]
        return frame.merge(plain[["date", *present]].rename(columns={c: f"raw_{c}" for c in present}),
                           on="date", how="left", validate="one_to_one")

    mode = "incremental" if full_start is not None else "full"
    requested_start = start_date
    adjusted = fetch(requested_start)
    if full_start is not None and full_start < start_date and _anchor_moved(path, adjusted):
        requested_start, adjusted, mode = full_start, fetch(full_start), "anchor_reset"
    return _save_daily(adjusted, symbol, "baostock", adjust, output_dir, requested_start, end_date,
                       logical_start=full_start or requested_start, fetch_mode=mode)


def download_daily(symbol: str, start_date: str, end_date: str, adjust: str = "qfq", provider: str = "baostock", output_dir: Path = DEFAULT_RAW_DIR, incremental: bool = False) -> Path:
    """Fetch one symbol's daily history.

    ``incremental=True`` asks only for what is missing: the request starts at
    the last stored session, not at ``start_date``.

    That is safe *between* corporate actions and unsafe across one. BaoStock
    anchors forward adjustment at the newest price, so a split or a dividend
    rescales every earlier row; the incremental fragment would then be on a new
    scale while the stored rows stayed on the old one. The seam looks like
    ordinary movement to every downstream check, which is what makes it worth
    this much machinery. ``_anchor_moved`` detects it from the overlap row and
    falls back to a full re-download, so the incremental path stays cheap on the
    ~99% of days with no corporate action and stays correct on the rest.

    Starting the request *at* the last stored session (rather than the day after)
    is what makes both of those possible: it re-fetches one row, which is
    simultaneously the provider-revision check for that row and the only date
    whose adjustment factor can reveal a moved anchor.
    """
    symbol, output_dir = normalize_symbol(symbol), Path(output_dir)
    full_start = None
    if incremental:
        last = _last_stored_date(output_dir / f"{symbol}_daily.parquet")
        if last is not None:
            full_start, start_date = start_date, last
    if provider == "baostock":
        _login_or_raise(baostock_login())
        _configure_socket_timeout()
        try:
            return _download_daily_logged(symbol, start_date, end_date, adjust, output_dir,
                                          full_start=full_start)
        finally:
            _close_baostock_session()
    if provider == "sina":
        # Sina needs no login and no shared session, so the incremental anchor
        # check runs the same way it does for akshare: fetch the last stored
        # session again and let ``_anchor_moved`` compare its adjusted/raw ratio
        # against what is on disk. The ratio is a step function in Sina's factor
        # table too, so a corporate action moves it exactly where BaoStock's
        # anchor would have.
        mode = "incremental" if full_start is not None else "full"
        requested_start = start_date
        adjusted = _sina_daily(symbol, requested_start, end_date, adjust)
        path = output_dir / f"{symbol}_daily.parquet"
        if full_start is not None and full_start < start_date and _anchor_moved(path, adjusted):
            requested_start, adjusted, mode = full_start, _sina_daily(
                symbol, full_start, end_date, adjust), "anchor_reset"
        return _save_daily(adjusted, symbol, "sina", adjust, output_dir, requested_start, end_date,
                           logical_start=full_start or requested_start, fetch_mode=mode)
    if provider != "akshare":
        raise ValueError(f"Unsupported data provider: {provider}")
    def fetch(begin: str) -> pd.DataFrame:
        frame = normalize_daily_frame(ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=begin,
                                                        end_date=end_date, adjust=adjust), symbol)
        plain = (frame.copy() if not adjust
                 else normalize_daily_frame(ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=begin,
                                                              end_date=end_date, adjust=""), symbol))
        cols = ["open", "high", "low", "close"]
        return frame.merge(plain[["date", *cols]].rename(columns={c: f"raw_{c}" for c in cols}),
                           on="date", how="left", validate="one_to_one")

    mode = "incremental" if full_start is not None else "full"
    requested_start = start_date
    adjusted = fetch(requested_start)
    if full_start is not None and full_start < start_date and _anchor_moved(
            output_dir / f"{symbol}_daily.parquet", adjusted):
        requested_start, adjusted, mode = full_start, fetch(full_start), "anchor_reset"
    return _save_daily(adjusted, symbol, provider, adjust, output_dir, requested_start, end_date,
                       logical_start=full_start or requested_start, fetch_mode=mode)


def download_many(symbols: Iterable[str], start_date: str, end_date: str, adjust: str = "qfq", provider: str = "baostock", output_dir: Path = DEFAULT_RAW_DIR, incremental: bool = False) -> tuple[list[Path], list[tuple[str, str]]]:
    """Download each symbol, retrying a symbol once after a dropped BaoStock login.

    BaoStock answers a request made on an expired session with ``10001001
    用户未登录`` — a failure of the session, not of the symbol. Without a retry
    one network blip leaves that symbol without a bar for the session, and the
    downstream coverage check then refuses to publish the whole cross-section.
    So each symbol gets exactly one retry, and only after a fresh ``bs.login()``
    succeeds; if that re-login fails, the run stops (``break``) as before. A
    symbol that only succeeded on the retry is not reported in ``failures``;
    its log line reads ``retried after re-login: saved ...`` instead of
    ``saved ...`` so the two paths stay distinguishable.
    """
    paths, failures, output_dir = [], [], Path(output_dir)
    skipped: list[tuple[str, str]] = []
    symbols = list(dict.fromkeys(normalize_symbol(s) for s in symbols))
    if not symbols:
        raise ValueError("No symbols configured. Add codes to config.toml or pass --symbols.")

    def attempt(symbol: str) -> tuple[Path | None, Exception | None]:
        try:
            if provider == "baostock":
                # The batch already holds an open session, so this calls the
                # session-free inner function rather than ``download_daily``
                # (which logs in and would drop the batch's session).
                if incremental:
                    last = _last_stored_date(output_dir / f"{symbol}_daily.parquet")
                    if last is not None:
                        return _download_daily_logged(symbol, last, end_date, adjust, output_dir,
                                                      full_start=start_date), None
                return _download_daily_logged(symbol, start_date, end_date, adjust, output_dir), None
            return download_daily(symbol, start_date, end_date, adjust, provider,
                                  output_dir, incremental=incremental), None
        except Exception as exc:
            return None, exc

    if provider == "baostock":
        _login_or_raise(baostock_login())
        _configure_socket_timeout()
    try:
        for index, symbol in enumerate(symbols, 1):
            print(f"[{index}/{len(symbols)}] Downloading {symbol} ...", flush=True)
            path, error = attempt(symbol)
            if error is not None:
                print(f"  failed: {error}", flush=True)
            retried = False
            if error is not None and provider == "baostock":
                _close_baostock_session()
                try:
                    _login_or_raise(baostock_login())
                except ProviderBlocked:
                    # A blocked account will refuse every remaining symbol too.
                    # Recording one failure per symbol would bury the real cause
                    # under a thousand identical lines, so this escapes the loop.
                    raise
                except ConnectionError:
                    failures.append((symbol, str(error)))
                    break
                _configure_socket_timeout()
                print(f"  re-login ok; retrying {symbol} once", flush=True)
                path, retry_error = attempt(symbol)
                if retry_error is None:
                    retried, error = True, None
                else:
                    print(f"  retry failed: {retry_error}", flush=True)
                    error = RuntimeError(f"{error} (retry after re-login failed too: {retry_error})")
            if isinstance(error, NotImplementedError):
                skipped.append((symbol, str(error)))
                print(f"  unsupported: {str(error)[:100]}", flush=True)
            elif error is not None:
                failures.append((symbol, str(error)))
            else:
                paths.append(path)
                print(f"  {'retried after re-login: saved' if retried else 'saved'} {path.name}", flush=True)
            time.sleep(0.1)
    finally:
        if provider == "baostock":
            _close_baostock_session()
    manifest_path = output_dir.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"schema_version": 2, "files": {}}
    manifest["last_fetch"] = {"symbols": symbols, "start": str(start_date), "end": str(end_date),
                              "success_count": len(paths), "skipped_count": len(skipped),
                              "downloaded_at": _utc_now()}
    manifest["failures"] = [{"symbol": s, "error": error} for s, error in failures]
    # Kept apart from ``failures``: a delisted security whose stored file is
    # already complete to its final session is not a broken download, and
    # mixing the two makes a clean run read as if three names were missing.
    manifest["skipped"] = [{"symbol": s, "reason": error} for s, error in skipped]
    _write_json(manifest_path, manifest)
    if not paths and not skipped:
        raise RuntimeError("No data downloaded. " + "; ".join(f"{s}: {e}" for s, e in failures))
    return paths, failures


def load_panel(input_dir: Path = DEFAULT_RAW_DIR, symbols: Iterable[str] | None = None, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
    input_dir = Path(input_dir)
    selected = {normalize_symbol(s) for s in symbols} if symbols is not None else None
    files = sorted(p for p in input_dir.glob("*_daily.parquet") if selected is None or p.stem.replace("_daily", "") in selected)
    if not files:
        raise FileNotFoundError(f"No selected *_daily.parquet files found in {input_dir}. Run fetch first.")
    panel = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    missing = [c for c in ("symbol", *_REQUIRED_COLUMNS) if c not in panel]
    if missing:
        raise ValueError(f"Local data is missing columns: {missing}")
    panel["symbol"] = panel["symbol"].map(normalize_symbol)
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
    panel = panel.dropna(subset=["symbol", "date", "close"])
    if start_date:
        panel = panel.loc[panel["date"] >= pd.Timestamp(start_date)]
    if end_date and str(end_date).lower() != "today":
        panel = panel.loc[panel["date"] <= pd.Timestamp(end_date)]
    return panel.drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"]).reset_index(drop=True)


def data_quality_summary(data_dir: Path | None = None) -> dict:
    data_dir = Path(data_dir or (PROJECT_ROOT / "data"))
    def read(name):
        path = data_dir / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest, universe = read("manifest.json"), read("universe.json")
    selected = universe.get("selected_symbols", [])
    entries = manifest.get("files", {})
    expected = selected or list(entries)
    present = {p.stem.replace("_daily", "") for p in (data_dir / "raw").glob("*_daily.parquet")}
    relevant = [entries[s] for s in expected if s in entries and s in present]
    limitations = list(universe.get("limitations", []))
    missing = [s for s in expected if s not in entries or s not in present]
    hash_mismatches = [s for s in expected if s in entries and s in present and
                       hashlib.sha256((data_dir / "raw" / f"{s}_daily.parquet").read_bytes()).hexdigest() != entries[s].get("sha256")]
    if missing:
        limitations.append(f"Missing selected daily files: {','.join(missing)}")
    raw_missing = sum(max(0, int(e.get("rows", 0)) - int(e.get("raw_price_rows", 0))) for e in relevant)
    status_missing = sum(max(0, int(e.get("rows", 0)) - int(e.get("status_rows", 0))) for e in relevant)
    if raw_missing or status_missing:
        limitations.append(f"Missing raw quote rows: {raw_missing}; missing trading-status rows: {status_missing}")
    if hash_mismatches:
        limitations.append(f"File hashes do not match manifest: {','.join(hash_mismatches)}")
    dataset_version = hashlib.sha256(json.dumps({s: entries[s].get("sha256") for s in expected if s in entries}, sort_keys=True).encode()).hexdigest()[:16]
    return {
        "manifest": manifest, "universe": universe, "coverage": {
            "selected_symbols": len(selected), "available_symbols": len(relevant),
            "rows": sum(int(e.get("rows", 0)) for e in relevant), "missing_symbols": missing,
            "hash_mismatches": hash_mismatches,
            "raw_price_missing_rows": raw_missing, "status_missing_rows": status_missing,
            "start": min((e["start"] for e in relevant), default=None),
            "end": max((e["end"] for e in relevant), default=None),
        }, "limitations": limitations, "source_verified": bool(universe.get("historical_snapshot_verified", False)),
        "cohort_definition": universe.get("selection_method", "Unversioned demonstration files"),
        "security_names": universe.get("security_names", {}), "calendar": read("calendar_metadata.json"),
        "dataset_version": dataset_version,
    }
