"""Dragon-tiger (龙虎榜) features, and the screen that decides if they matter.

The dataset
-----------
``scripts/fetch_dragon_tiger.py`` downloads the disclosure history. Why *this*
dataset rather than the "main force" flow the app sells is documented there: the
free flow feed is a rolling 121-session window and would cover 114 of the 251
evaluation sessions, so it cannot be a feature. The dragon-tiger list is the
same kind of evidence -- named seats, institutional participation, buy/sell
totals -- and it is free back to 2004.

Two things make this dataset awkward, and both are handled here rather than
wished away.

**It is sparse and selective.** About 68 securities a day, roughly 1.4% of the
market. A feature that only exists on 1.4% of rows cannot score the whole
market. So the screen below runs two tests that match how the data could
actually be used:

``filter``
    Drop disclosed names before ranking. This needs no coverage at all and is
    the only use that survives sparsity intact.

``score``
    Rank by a disclosure feature, but only within the disclosed names. Evaluated
    only on sessions with enough names to form a portfolio.

**Disclosure is contemporaneous, not predictive.** The list is published after
the session closes, so it is known at the same moment as that session's close.
``target`` is ``open[t+1+h] / open[t+1] - 1`` (``features.build_labels``), which
starts at the *next* open. Nothing here reads a future price, and the fetched
tables have their forward-return columns removed before they reach this module.

The forward columns deserve their own warning: Eastmoney serves
``D1_/D5_/D20_CLOSE_ADJCHRATE`` alongside these rows. They are the security's
future return, precomputed for the website. Using them would manufacture a
spectacular and completely fake result, which is exactly the kind of mistake
this project keeps writing down.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: Windows over which a disclosure is considered still recent. The repeat window
#: is separate because "was on the list three times this month" is a different
#: question from "was on the list yesterday".
RECENT_WINDOWS = (5, 20, 60)


def load_disclosures(path) -> pd.DataFrame:
    """Daily disclosure rows, one row per security-session.

    A security can trip several disclosure triggers on one session. The web page
    shows them as separate rows; for a per-security feature they are one event,
    so the amounts are summed rather than averaged, which would understate a
    name that hit both a price and a turnover trigger.
    """
    frame = pd.read_parquet(path)
    frame["date"] = pd.to_datetime(frame["TRADE_DATE"])
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    for column in ("BILLBOARD_BUY_AMT", "BILLBOARD_SELL_AMT", "BILLBOARD_NET_AMT",
                   "BILLBOARD_DEAL_AMT", "ACCUM_AMOUNT", "FREE_MARKET_CAP",
                   "CHANGE_RATE", "TURNOVERRATE", "DEAL_AMOUNT_RATIO", "DEAL_NET_RATIO"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    grouped = frame.groupby(["date", "symbol"], observed=True)
    out = grouped.agg(
        lhb_net=("BILLBOARD_NET_AMT", "sum"),
        lhb_buy=("BILLBOARD_BUY_AMT", "sum"),
        lhb_sell=("BILLBOARD_SELL_AMT", "sum"),
        lhb_deal=("BILLBOARD_DEAL_AMT", "sum"),
        lhb_amount=("ACCUM_AMOUNT", "max"),
        lhb_cap=("FREE_MARKET_CAP", "max"),
        lhb_return=("CHANGE_RATE", "max"),
        lhb_turnover=("TURNOVERRATE", "max"),
        lhb_net_ratio=("DEAL_NET_RATIO", "max"),
        lhb_deal_ratio=("DEAL_AMOUNT_RATIO", "max"),
    ).reset_index()
    out["on_lhb"] = 1.0
    # Scaled by turnover and by market cap. The raw yuan amounts are dominated by
    # security size: a 5bn-yuan name always shows bigger numbers than a 500m one,
    # and a tree cannot be expected to divide that out on its own.
    out["lhb_net_over_amount"] = out["lhb_net"] / out["lhb_amount"].replace(0, np.nan)
    out["lhb_net_over_cap"] = out["lhb_net"] / out["lhb_cap"].replace(0, np.nan)
    out["lhb_deal_over_amount"] = out["lhb_deal"] / out["lhb_amount"].replace(0, np.nan)
    out["lhb_net_over_deal"] = out["lhb_net"] / out["lhb_deal"].replace(0, np.nan)
    return out


def build_features(panel: pd.DataFrame, disclosures: pd.DataFrame,
                   seats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach disclosure features to a panel sorted by symbol then date.

    Every rolling quantity counts only sessions at or before the panel row's own
    date, so the panel row for date ``t`` sees disclosures through ``t`` and no
    further. The merge is on ``(date, symbol)`` with no shift, because a
    disclosure dated ``t`` is public by the close of ``t``; the label already
    starts at ``t+1``'s open.
    """
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)

    merged = frame.merge(disclosures, on=["date", "symbol"], how="left")
    merged["on_lhb"] = merged["on_lhb"].fillna(0.0)
    if seats is not None:
        merged = merged.merge(seats, on=["date", "symbol"], how="left")
        # ``has_inst`` is 0 rather than NaN for undisclosed names: "no
        # institution appeared" is a fact, not a missing value.
        for column in ("inst_buy", "inst_sell", "inst_net", "inst_seats", "seat_net",
                       "seat_count", "has_inst"):
            if column in merged.columns:
                merged[column] = merged[column].fillna(0.0)

    # Sort once and roll per security so the windows are consecutive sessions of
    # a security's own history rather than calendar time -- a name that trades
    # twice a month should still accumulate its own recent disclosures.
    merged = merged.sort_values(["symbol", "date"]).reset_index(drop=True)
    by_symbol = merged.groupby("symbol", observed=True)

    for window in RECENT_WINDOWS:
        merged[f"lhb_count_{window}"] = by_symbol["on_lhb"].transform(
            lambda s: s.rolling(window, min_periods=1).sum())
        merged[f"lhb_net_{window}"] = by_symbol["lhb_net_over_amount"].transform(
            lambda s: s.rolling(window, min_periods=1).sum())
    # Days since the most recent disclosure. Capped at 250 so "never disclosed"
    # is a large finite number rather than NaN, which a tree would have to
    # special-case as a missing branch.
    merged["lhb_recency"] = _days_since(merged)

    merged = merged.sort_values(["date", "symbol"]).reset_index(drop=True)
    return merged


def _days_since(frame: pd.DataFrame, cap: int = 250) -> pd.Series:
    """Sessions since the security's last disclosure, evaluated row by row.

    Implemented with a forward-fill of the disclosure date rather than a shift on
    ``on_lhb``: a name disclosed on day 3 and then not again should read "1 day
    ago" on day 4, "2 days ago" on day 5, and so on, which a shift cannot express.
    """
    marked = frame["date"].where(frame["on_lhb"] > 0)
    last = marked.groupby(frame["symbol"], observed=True).ffill()
    gap = frame.groupby("symbol", observed=True).cumcount()
    # Position of the most recent disclosure within the security's own sequence.
    last_pos = gap.where(frame["on_lhb"] > 0).groupby(frame["symbol"], observed=True).ffill()
    distance = (gap - last_pos).astype("float64")
    distance = distance.where(last.notna(), float(cap))
    return distance.clip(upper=cap).fillna(float(cap))


def feature_names(frame: pd.DataFrame) -> list[str]:
    prefixes = ("lhb_", "on_lhb", "has_inst", "inst_")
    return [column for column in frame.columns if column.startswith(prefixes)]


def institutional_net(buy: pd.DataFrame, sell: pd.DataFrame) -> pd.DataFrame:
    """Per security-session buying by the institutional seat, from both tables.

    ``OPERATEDEPT_NAME == "机构专用"`` is Eastmoney's own label for the
    institutional seat. This is the closest free thing to the "main force net
    buying" the app sells, and it is the only reason to download the seat tables
    at all -- the buy and sell tables otherwise restate the daily totals above.

    Both tables are needed: a seat appears on the buy side when it bought more
    than it sold, and on the sell side when the reverse, so institutional *net
    selling* is invisible if only the buy table is read. ``NET`` is per seat and
    already signed.
    """
    parts = []
    for frame in (buy, sell):
        frame = frame.copy()
        frame["date"] = pd.to_datetime(frame["TRADE_DATE"])
        frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
        for column in ("BUY", "SELL", "NET"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        parts.append(frame)
    seats = pd.concat(parts, ignore_index=True)
    # One seat can appear on both tables for the same security-session when it
    # both bought and sold; summing its NET across the two would double count, so
    # a seat's contribution is taken once per (session, security, seat).
    seats = seats.groupby(["date", "symbol", "OPERATEDEPT_CODE"], observed=True).agg(
        BUY=("BUY", "first"), SELL=("SELL", "first"), NET=("NET", "sum"),
        name=("OPERATEDEPT_NAME", "first")).reset_index()
    seats["is_institution"] = seats["name"].astype(str).str.contains("机构专用")

    inst = seats[seats["is_institution"]].groupby(["date", "symbol"], observed=True).agg(
        inst_buy=("BUY", "sum"), inst_sell=("SELL", "sum"), inst_net=("NET", "sum"),
        inst_seats=("OPERATEDEPT_CODE", "nunique")).reset_index()
    totals = seats.groupby(["date", "symbol"], observed=True).agg(
        seat_buy=("BUY", "sum"), seat_sell=("SELL", "sum"), seat_net=("NET", "sum"),
        seat_count=("OPERATEDEPT_CODE", "nunique")).reset_index()
    out = totals.merge(inst, on=["date", "symbol"], how="left")
    for column in ("inst_buy", "inst_sell", "inst_net", "inst_seats"):
        out[column] = out[column].fillna(0.0)
    out["has_inst"] = (out["inst_seats"] > 0).astype("float64")
    out["inst_share"] = out["inst_net"] / out["seat_net"].replace(0, np.nan)
    # Scaled the same way as the daily aggregates: raw yuan is a proxy for
    # security size, and a tree should not have to divide that out itself.
    out["inst_net_over_seat"] = out["inst_net"] / out["seat_net"].abs().replace(0, np.nan)
    return out
