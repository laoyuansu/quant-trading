"""As-of-close features and next-open labels, aligned to one market calendar."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_60",
    "volatility_20", "volume_ratio_20", "range_pct", "ma_gap_20",
    "ma_gap_60", "volume_change_5", "close_location", "intraday_return",
    "downside_volatility_20", "momentum_reversal",
]


def market_calendar(panel: pd.DataFrame) -> pd.DatetimeIndex:
    observed = pd.DatetimeIndex(pd.to_datetime(panel["date"]).dropna().unique()).sort_values()
    supplied = panel.attrs.get("market_calendar")
    if supplied is not None and len(supplied) and len(observed):
        calendar = pd.DatetimeIndex(pd.to_datetime(supplied)).dropna().sort_values().unique()
        calendar = calendar[(calendar >= observed.min()) & (calendar <= observed.max())]
        if len(observed.difference(calendar)):
            raise ValueError("行情日期不在提供的市场交易日历中。")
        return calendar
    return observed


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Only backward-looking data; the newest date does not need a target."""
    if panel.empty:
        raise ValueError("行情数据为空。")
    source = panel.copy()
    source["date"] = pd.to_datetime(source["date"])
    source["symbol"] = source["symbol"].astype(str).str.zfill(6)
    dates = market_calendar(source)
    # pandas compares attrs while concatenating groups; a DatetimeIndex in attrs
    # has array-valued equality. Calendar was already captured above.
    source.attrs = {}
    pieces = []
    for symbol, rows in source.groupby("symbol", sort=False):
        rows = rows.drop_duplicates("date", keep="last").set_index("date").sort_index()
        # Reindex before calculating windows: missing sessions must not silently
        # turn a five-session statistic into a five-available-observation statistic.
        frame = rows.reindex(dates)
        available = frame["close"].notna()
        close = pd.to_numeric(frame["close"], errors="coerce")
        volume = pd.to_numeric(frame["volume"], errors="coerce")
        one = close.pct_change(fill_method=None)
        for window in (1, 5, 10, 20, 60):
            frame[f"ret_{window}"] = close.pct_change(window, fill_method=None)
        frame["volatility_20"] = one.rolling(20, min_periods=20).std()
        frame["downside_volatility_20"] = one.clip(upper=0).rolling(20, min_periods=20).std()
        frame["volume_ratio_20"] = volume / volume.rolling(20, min_periods=20).mean().replace(0, np.nan)
        frame["range_pct"] = (frame["high"] - frame["low"]) / close.replace(0, np.nan)
        frame["ma_gap_20"] = close / close.rolling(20, min_periods=20).mean() - 1
        frame["ma_gap_60"] = close / close.rolling(60, min_periods=60).mean() - 1
        frame["volume_change_5"] = volume.pct_change(5, fill_method=None)
        spread = (frame["high"] - frame["low"]).replace(0, np.nan)
        frame["close_location"] = ((close - frame["low"]) / spread).fillna(0.5)
        frame["intraday_return"] = close / frame["open"].replace(0, np.nan) - 1
        frame["momentum_reversal"] = frame["ret_20"] - frame["ret_5"]
        frame["symbol"] = symbol
        frame["date"] = dates
        # A suspended stock can have stale prices and zero volume. Do not create
        # new candidates from it, while execution still retains existing holdings.
        ready = available & (volume > 0)
        if "tradestatus" in frame:
            ready &= pd.to_numeric(frame["tradestatus"], errors="coerce").fillna(1).ne(0)
        pieces.append(frame.loc[ready].reset_index(drop=True))
    data = pd.concat(pieces, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    return data.dropna(subset=FEATURES).sort_values(["date", "symbol"]).reset_index(drop=True)


def build_labels(panel: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """t+1 open -> t+1+h open, using exact market sessions, not row shifts."""
    if horizon < 1:
        raise ValueError("horizon 必须至少为 1 个交易日。")
    source = panel.copy()
    source["date"] = pd.to_datetime(source["date"])
    source["symbol"] = source["symbol"].astype(str).str.zfill(6)
    dates = market_calendar(source)
    source.attrs = {}
    pieces = []
    for symbol, rows in source.groupby("symbol", sort=False):
        frame = rows.drop_duplicates("date", keep="last").set_index("date").reindex(dates)
        opening = pd.to_numeric(frame["open"], errors="coerce").where(lambda x: x > 0)
        tradable = opening.notna()
        if "tradestatus" in frame:
            tradable &= pd.to_numeric(frame["tradestatus"], errors="coerce").fillna(0).eq(1)
        else:
            tradable &= pd.to_numeric(frame["volume"], errors="coerce").gt(0)
        start = pd.Series(dates, index=dates).shift(-1)
        end = pd.Series(dates, index=dates).shift(-(horizon + 1))
        value = opening.shift(-(horizon + 1)) / opening.shift(-1) - 1
        valid = tradable.shift(-1, fill_value=False) & tradable.shift(-(horizon + 1), fill_value=False)
        pieces.append(pd.DataFrame({
            "date": dates, "symbol": symbol, "next_return": value.where(valid).to_numpy(),
            "label_start_date": start.to_numpy(), "label_end_date": end.to_numpy(),
        }))
    labels = pd.concat(pieces, ignore_index=True)
    labels["target"] = labels["next_return"] - labels.groupby("date")["next_return"].transform("mean")
    labels["horizon"] = horizon
    return labels


def build_dataset(panel: pd.DataFrame, horizon: int = 5, features: pd.DataFrame | None = None) -> pd.DataFrame:
    data = build_features(panel) if features is None else features.copy()
    # Return feature-ready rows even when the future is unknown. Train filters
    # labels; inference is never allowed to depend on their availability.
    return data.merge(build_labels(panel, horizon), on=["date", "symbol"], how="left", validate="one_to_one")
