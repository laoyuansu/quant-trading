"""Sina as the price source: raw OHLCV plus a separate adjustment-factor table.

Why this exists
---------------
BaoStock's free endpoint was blacklisted on 2026-10-29 — ``10001011`` from both a
domestic and an overseas exit IP, on ``anonymous`` *and* on a freshly registered
account. The nearby Eastmoney kline endpoint refuses the connection outright
(``RemoteDisconnected``), while its quote snapshot still answers, so it is
anti-scraping rather than a network fault. Sina answers all of it.

How the two halves fit
----------------------
``getKLineData`` returns **unadjusted** OHLCV (its ``adjust`` parameter is not
part of that endpoint; qfq and raw come back byte-identical). The adjustment
factor lives in a separate ``qfq.js`` / ``hfq.js`` companion, one entry per
corporate-action date. Adjusted price is ``raw / factor``: the newest factor is
1.0 and older ones are larger, so dividing pulls historical prices down.

Measured against the BaoStock files already on disk (2026-10-29):

* raw open/high/low/close — identical to the last digit, 2836 overlapping days;
* volume — identical to floating-point noise;
* factor *dates* — the same twelve ex-dividend days, 2015 through 2026;
* factor *values* — agree to ~1e-7 from 2019 onward;
* adjusted close — agrees to ~1e-7 for symbols with no split, and to ~7e-4 for
  symbols whose pre-2019 splits the two vendors model differently.

That last point is a real limitation, not a rounding artifact, and it is why
:func:`compare_with_baostock` exists: any symbol that disagrees beyond the
tolerance is reported instead of silently written.
"""
from __future__ import annotations

import json
import re
import time
from typing import Iterable

import numpy as np
import pandas as pd
import requests

KLINE_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
FACTOR_URL = "https://finance.sina.com.cn/realstock/company/{symbol}/{kind}.js"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
    "Referer": "https://finance.sina.com.cn",
}

#: ``datalen`` is capped server-side at 5000 rows, roughly 2005 to the present —
#: enough for the 2015 start this project uses, but not the full listing history.
MAX_ROWS = 5000

#: Tolerance for "the two vendors agree". BaoStock's own incremental-merge check
#: uses 1e-6; the factor tables agree to ~1e-7, so anything larger is a genuine
#: modelling difference and must not be written as if it were the same series.
AGREEMENT_RTOL = 1e-6


class SeriesUnavailable(NotImplementedError):
    """This vendor has no series for this code — a fact about the code, not the run.

    Sina answers an empty list for securities that stopped trading long ago: the
    three delisted names at the head of the SSE queue (``600001`` Hangang,
    ``600002`` Qilu Petrochemical, ``600003`` ST Dongbei High-speed, delisted
    2006-2010) all returned nothing, which aborted a batch after three failures.
    That is the same shape as the BaoStock BSE block: a per-symbol fact spending
    the run's failure budget and stopping the symbols that would have worked.

    Subclassing ``NotImplementedError`` means :func:`market_data.is_symbol_level_failure`
    already treats it as "skip this one" without a new branch.
    """


def _session() -> requests.Session:
    """A session that ignores the OS proxy.

    ``requests`` reads the Windows system proxy, which a running Clash sets to
    ``127.0.0.1:7897``. Sina and Eastmoney are domestic, so sending them through
    an overseas exit fails: measured ``RemoteDisconnected`` from Eastmoney's
    kline endpoint with the proxy in play and HTTP 200 without it.
    """
    session = requests.Session()
    session.trust_env = False
    session.headers.update(HEADERS)
    return session


def provider_code(security_id: str, exchange: str | None = None) -> str:
    """``SSE:600000`` -> ``sh600000``. BSE has no Sina series (see :func:`supports`)."""
    if ":" in security_id:
        exchange, symbol = security_id.split(":", 1)
    else:
        symbol = security_id
    if exchange is None:
        raise ValueError(f"exchange required for bare symbol {security_id!r}")
    prefix = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}.get(exchange)
    if prefix is None:
        raise ValueError(f"unknown exchange {exchange!r}")
    return f"{prefix}{symbol}"


def exchange_of(symbol: str) -> str:
    """``600000`` -> ``SSE``. The inverse of :func:`provider_code`.

    ``data.download_daily`` takes bare six-digit symbols, but Sina's URL needs
    the exchange prefix and :func:`supports` needs the exchange name, so the
    inference has to exist somewhere. It is kept here, next to the prefix table
    it mirrors, rather than duplicated in the caller.

    The ranges match ``data._baostock_code`` except at 920: those are Beijing
    codes and must map to ``BSE`` so :func:`supports` rejects them, not to
    ``SSE`` where they would be requested and come back empty.
    """
    value = str(symbol).strip().split(".")[-1].zfill(6)
    if value.startswith("920") or value.startswith(("4", "8")):
        return "BSE"
    if value.startswith(("5", "6", "9")):
        return "SSE"
    if value.startswith(("0", "1", "2", "3")):
        return "SZSE"
    raise ValueError(f"Cannot infer exchange for symbol {symbol!r}")


def supports(exchange: str) -> bool:
    """BSE is excluded on evidence, not on principle.

    Sina does answer for ``bj`` codes, but the series stopped at 2025-09-30 when
    measured on 2026-10-29 — a 13-month hole presented without any error. Tencent
    returns an empty list for the same codes. Neither is usable for this project,
    which needs the series current through today.
    """
    return exchange != "BSE"


def fetch_raw(symbol: str, rows: int = MAX_ROWS, session: requests.Session | None = None,
              timeout: float = 30) -> pd.DataFrame:
    """Unadjusted daily bars, oldest first, columns ``date open high low close volume``."""
    session = session or _session()
    response = session.get(KLINE_URL, params={"symbol": symbol, "scale": 240,
                                              "ma": "no", "datalen": min(rows, MAX_ROWS)},
                           timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not payload:
        raise SeriesUnavailable(f"新浪没有 {symbol} 的日线序列（多为已退市或长期无成交的代码）")
    frame = pd.DataFrame(payload)
    if "day" not in frame:
        raise ValueError(f"Sina payload for {symbol} has no 'day' column: {list(frame)[:6]}")
    frame["date"] = pd.to_datetime(frame["day"])
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return (frame[["date", "open", "high", "low", "close", "volume"]]
            .sort_values("date").reset_index(drop=True))


def fetch_factors(symbol: str, kind: str = "qfq", session: requests.Session | None = None,
                  timeout: float = 20) -> pd.DataFrame:
    """The adjustment-factor table, oldest first, columns ``date factor share``.

    One row per corporate-action date. A bar belongs to the most recent factor
    date at or before it, which is *not* linear interpolation: interpolating
    across two factor dates invents intermediate values and turned a 1e-7 gap
    into 0.3 during development.

    ``share`` is the share-count multiplier from the same JSON entry (field
    ``s``), and it answers a different question than ``factor``. For a fund,
    Sina's ``factor`` is 1.0 throughout even across a real split: it adjusts the
    price series for distributions, not for share-count changes. ``share`` does
    move — 513770's 2025-09-01 entry carries ``s = 2.0``, which is exactly the
    1:2 split that halved its quoted price. Without this column a fund's split
    is invisible to :mod:`quant_stock.etf`, which is how a -49% day reached the
    stored series during the 2026-10 migration.
    """
    session = session or _session()
    response = session.get(FACTOR_URL.format(symbol=symbol, kind=kind), timeout=timeout)
    response.raise_for_status()
    match = re.search(r"=\s*(\{.*\})", response.text, re.S)
    if not match:
        raise ValueError(f"Sina factor file for {symbol} is not a JSON assignment")
    entries = json.loads(match.group(1)).get("data") or []
    if not entries:
        # An empty table is a real answer, not a failure: it means no
        # corporate action has ever moved this price, so adjusted equals
        # unadjusted. ``sh689009`` (the STAR-market CDR) returns
        # ``{"total":0,"data":[]}`` while its kline data is perfectly normal,
        # and treating that as an error cost the one failure in a 5,535-symbol
        # backfill. A factor of 1.0 through history is the correct model.
        return pd.DataFrame({"date": [pd.Timestamp("1900-01-01")], "factor": [1.0],
                             "share": [1.0]})
    return pd.DataFrame([(pd.Timestamp(entry["d"]), float(entry["f"]),
                          float(entry.get("s") or 1.0)) for entry in entries],
                        columns=["date", "factor", "share"]
                        ).sort_values("date").reset_index(drop=True)


def apply_factors(bars: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Divide raw prices by the factor in force on each date.

    A bar dated before the earliest factor date keeps that earliest factor
    (``side='right'`` minus one, clipped at zero) rather than becoming NaN: Sina
    carries a sentinel ``1900-01-01`` row precisely so that pre-listing bars are
    covered, and dropping them would silently shorten the history.
    """
    if factors.empty:
        raise ValueError("empty factor table")
    dates = factors["date"].values
    index = np.clip(np.searchsorted(dates, bars["date"].values, side="right") - 1, 0, None)
    factor = factors["factor"].values[index]
    result = bars.copy()
    result["factor"] = factor
    for column in ("open", "high", "low", "close"):
        result[f"adj_{column}"] = result[column] / result["factor"]
    if "share" in factors:
        # Carried through, not applied: the share count is what a fund needs to
        # tell a split from a distribution, and dividing prices by it here would
        # double-count the adjustment the fund track performs itself.
        result["share"] = factors["share"].values[index]
    return result


def fetch_pair(symbol: str, session: requests.Session | None = None) -> pd.DataFrame:
    """Adjusted and raw prices together, which is the shape the loader stores."""
    session = session or _session()
    bars = fetch_raw(symbol, session=session)
    return apply_factors(bars, fetch_factors(symbol, session=session))


def restore_suspended_days(bars: pd.DataFrame, calendar, ipo_date=None,
                           out_date=None) -> pd.DataFrame:
    """Add the sessions Sina omitted, marked ``tradestatus = 0``.

    Sina's kline endpoint returns only sessions that traded. Measured across 62
    symbols and 4095 missing sessions, **every** one was a halted day — not one
    was a gap for another reason — so "no bar on a session that exists" carries
    the same information BaoStock's ``tradestatus = 0`` row does.

    Only sessions inside the security's own listing window are filled. Without
    that bound the eleven years between the calendar's start and a 2024 listing
    would be ten thousand fabricated suspension rows.
    """
    if calendar is None or len(calendar) == 0:
        return bars
    result = bars.sort_values("date").reset_index(drop=True)
    if result.empty:
        return result
    first = pd.Timestamp(ipo_date) if ipo_date else result["date"].min()
    last = pd.Timestamp(out_date) if out_date else result["date"].max()
    window = pd.DatetimeIndex(calendar)
    window = window[(window >= max(first, result["date"].min())) & (window <= last)]
    missing = window.difference(pd.DatetimeIndex(result["date"]))
    if len(missing) == 0:
        return result
    halted = pd.DataFrame({
        "date": missing,
        "open": np.nan, "high": np.nan, "low": np.nan, "close": np.nan, "volume": 0.0,
        "factor": np.nan, "adj_open": np.nan, "adj_high": np.nan,
        "adj_low": np.nan, "adj_close": np.nan, "preclose": np.nan,
        "tradestatus": 0.0,
    })
    result["tradestatus"] = 1.0
    combined = pd.concat([result, halted], ignore_index=True)
    return combined.sort_values("date").reset_index(drop=True)


def derive_reference_price(pair: pd.DataFrame) -> pd.DataFrame:
    """Fill ``preclose`` from the previous unadjusted close, reset at ex-dates.

    ``preclose`` is the exchange's reference price for the day: yesterday's
    close, *except* on an ex-dividend date, where it is yesterday's close
    adjusted for the distribution. Measured against BaoStock over 2835 sessions,
    carrying the previous close forward was exact on 2823 of them and wrong only
    on the 12 ex-dividend dates — 2.3% on the worst one.

    The factor column identifies those dates exactly, because a factor step *is*
    an ex-date. On such a day the reference price is reconstructible rather than
    merely unknowable:

        preclose[t] = close[t-1] * (factor[t] / factor[t-1])

    This is not an approximation. Sina normalises the factor to 1.0 at the newest
    date and defines ``adj_close = close / factor``, so the adjusted return
    ``adj_close[t]/adj_close[t-1] - 1`` equals ``close[t]/preclose[t] - 1`` by
    construction — verified to 2.2e-16 across every row of 000878 and 688563,
    ex-dates included. The earlier version of this function left those days NaN
    and called them unknowable; that was wrong, and it cost the two newest-row
    ``preclose`` values on 2026-10-29, which is what "can this be traded today"
    reads.

    The first row of the window is still NaN: there is no prior close inside the
    frame to carry, and no factor step to apply.
    """
    result = pair.copy().sort_values("date").reset_index(drop=True)
    previous_close = result["close"].shift(1)
    previous_factor = result["factor"].shift(1)
    ex_date = previous_factor.notna() & (result["factor"] != previous_factor)
    step = result["factor"] / previous_factor
    result["preclose"] = previous_close.where(~ex_date, previous_close * step)
    return result


def compare_with_baostock(candidate: pd.DataFrame, reference: pd.DataFrame,
                          rtol: float = AGREEMENT_RTOL) -> dict:
    """Measure agreement on the overlapping days; report rather than assume.

    ``candidate`` may carry either the long form from :func:`fetch_pair`
    (``adj_close`` + ``close``) or the stored form that :func:`market_data._fetch_pair`
    produces (``close`` + ``raw_close``); both are accepted because the two call
    sites have different shapes and a comparison that only understands one of
    them reports a column error instead of an answer.

    ``reference`` is an existing BaoStock bar file: adjusted prices in
    ``open/high/low/close`` and unadjusted in ``raw_*``. The vendors are expected
    to agree on raw prices unconditionally and on adjusted prices within
    ``rtol``; adjusted prices are the only place a modelling difference hides.
    """
    left = reference.copy()
    left["date"] = pd.to_datetime(left["date"])

    candidate = candidate.copy()
    candidate["date"] = pd.to_datetime(candidate["date"])
    if "adj_close" in candidate:
        adjusted = candidate["adj_close"]
    elif "raw_close" in candidate:
        adjusted = candidate["close"]   # stored form: close *is* the adjusted one
    else:
        adjusted = candidate["close"]
    if "adj_close" in candidate:
        unadjusted = candidate["close"]
    elif "raw_close" in candidate:
        unadjusted = candidate["raw_close"]
    else:
        unadjusted = candidate["close"]
    right = pd.DataFrame({"date": candidate["date"].values,
                          "n_adj_close": adjusted.values,
                          "n_close": unadjusted.values})

    common = left.merge(right, on="date", how="inner")
    if common.empty:
        return {"overlap": 0, "reason": "no overlapping dates"}

    def agreement(a: str, b: str) -> tuple[bool, float]:
        x = pd.to_numeric(common[a], errors="coerce")
        y = pd.to_numeric(common[b], errors="coerce")
        relative = ((x - y).abs() / x.abs().clip(lower=1e-12)).max()
        return bool(np.allclose(x, y, rtol=rtol, atol=rtol, equal_nan=True)), float(relative)

    if "close" not in left:
        return {"overlap": int(len(common)), "reason": "reference has no adjusted close"}
    adjusted_ok, adjusted_rel = agreement("close", "n_adj_close")
    raw_ok, raw_rel = (agreement("raw_close", "n_close") if "raw_close" in left
                       else (None, None))
    return {
        "overlap": int(len(common)),
        "first": str(common["date"].min().date()),
        "last": str(common["date"].max().date()),
        "adjusted_agrees": adjusted_ok,
        "adjusted_max_rel": adjusted_rel,
        "raw_agrees": raw_ok,
        "raw_max_rel": raw_rel,
    }
