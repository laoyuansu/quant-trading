"""Candidate features the frozen fifteen do not contain.

Why these and not others
------------------------
``features.py`` builds 37 columns from OHLCV. The frozen fifteen are the ones the
model trains on; the other 22 are already computed and are screened separately.
This module adds what the source *cannot* express, because every column
``features.py`` writes is a per-security quantity computed from that security's
own price path. Nothing in it is cross-sectional, nothing uses the exchange, and
nothing uses the price level.

Four families, each with a reason to believe it might matter at the top of a
ranking in a falling market:

``xs_*``
    Cross-sectional rank of an existing feature. The model sees raw values, so
    it must learn "is 3% below the 20-day average a lot today?" from scratch,
    and that answer changes with the market's overall dispersion. A percentile
    makes the question stationary. This is the family most likely to help,
    because it fixes a real weakness of tree models on drifting scales.

``excess_*``
    A security's return minus its exchange's equal-weight return. Shenzhen and
    Shanghai behave differently in size and volatility composition, and a
    market-wide feature cannot tell "fell 5%" from "fell 5% while its peers fell
    6%". This is the cheapest available proxy for the relative-strength effects
    that a sector decomposition would capture, and the panel has the exchange.

``price_*``
    The raw price level and its rank. Nominal price correlates with lot size,
    which changes who can trade it and how much a given cash book can spread --
    and the earlier report found B1 held the *highest*-priced names. Price is
    not a return predictor in theory; in this market structure it may proxy for
    something that is.

``session_*``
    Position within the recent range: where today's close sits in the 60-day
    high/low band, and how far the band itself has compressed. ``close_location``
    already covers the intraday version of this; the 60-day version is absent.

Nothing here is claimed to work. The screen decides, on portfolio terms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_candidates(panel: pd.DataFrame, base_features: list[str]) -> pd.DataFrame:
    """Attach every candidate column to a panel already run through ``build_features``.

    ``panel`` must carry ``date``, ``symbol``, ``exchange``, ``close``,
    ``raw_close`` and the frozen features. Rows are assumed sorted by symbol
    then date, which is what ``build_features`` expects and returns.
    """
    frame = panel.copy()
    grouped = frame.groupby("date", observed=True)

    # --- family 1: cross-sectional ranks of existing features -----------------
    for name in ("ma_gap_20", "ma_gap_60", "ret_5", "ret_20", "volatility_20",
                 "downside_volatility_20", "range_pct", "volume_ratio_20"):
        if name in frame.columns:
            frame[f"xs_{name}"] = grouped[name].rank(pct=True)

    # --- family 2: return in excess of the security's own exchange ------------
    # The exchange mean is equal-weight and computed per session, so a broad
    # market move cancels and what remains is the relative move.
    if "exchange" in frame.columns:
        for source, label in (("ret_5", "ret_5"), ("ret_20", "ret_20")):
            if source not in frame.columns:
                continue
            peer = frame.groupby(["date", "exchange"], observed=True)[source].transform("mean")
            frame[f"excess_{label}"] = frame[source] - peer
        if {"ret_5", "ret_20"}.issubset(frame.columns):
            # A short-horizon reversal *on top of* the medium-term move: the
            # combination is what "recently weak within a weak sector" looks like.
            frame["excess_spread"] = frame["excess_ret_5"] - frame["excess_ret_20"]

    # --- family 3: price level ------------------------------------------------
    price = pd.to_numeric(frame.get("raw_close", frame["close"]), errors="coerce")
    frame["price_level"] = price
    frame["price_rank"] = frame.groupby("date", observed=True)["price_level"].rank(pct=True)
    # Log price keeps the scale tame for a tree model without changing its rank.
    frame["log_price"] = np.log(price.where(price > 0))

    # --- family 4: position in the 60-session range ---------------------------
    # Computed once per symbol rather than inside a transform: each transform
    # call re-runs all three rolling windows, and the group count here is the
    # security count, so doing it three times is needlessly slow.
    by_symbol = frame.groupby("symbol", observed=True)["close"]
    rolling_high = by_symbol.transform(lambda s: s.rolling(60, min_periods=40).max())
    rolling_low = by_symbol.transform(lambda s: s.rolling(60, min_periods=40).min())
    rolling_mean = by_symbol.transform(lambda s: s.rolling(60, min_periods=40).mean())
    span = (rolling_high - rolling_low).replace(0, np.nan)
    frame["session_range_position"] = (frame["close"] - rolling_low) / span
    # How narrow the band is, relative to price: a compressed range is the
    # classic setup that precedes an expansion, in either direction.
    frame["session_range_width"] = span / rolling_mean.replace(0, np.nan)

    return frame


def candidate_names(frame: pd.DataFrame, base_features: list[str]) -> list[str]:
    """Every column this module added, in a stable order."""
    prefixes = ("xs_", "excess_", "price_", "log_price", "session_")
    return [column for column in frame.columns
            if column.startswith(prefixes) and column not in base_features]
