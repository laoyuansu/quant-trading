"""As-of-close features and next-open labels, aligned to one market calendar."""
from __future__ import annotations

import numpy as np
import pandas as pd

#: The fifteen price-volume features the phase-one twelve experiments were
#: trained on. They are frozen: the artifacts under ``outputs/research`` were
#: produced with exactly this list, and changing it silently changes what those
#: numbers mean.
BASE_FEATURES = [
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_60",
    "volatility_20", "volume_ratio_20", "range_pct", "ma_gap_20",
    "ma_gap_60", "volume_change_5", "close_location", "intraday_return",
    "downside_volatility_20", "momentum_reversal",
]

#: Features added on top of the frozen fifteen, following the Alpha158 families
#: that can be built honestly from the columns this panel already carries
#: (open/high/low/close/volume/amount/turnover). Every one is backward-looking
#: over the same session grid as the base set, so they inherit the same
#: reindexing guarantee: a window never silently spans fewer sessions than it
#: claims.
EXTENDED_FEATURES = [
    # --- momentum at intermediate lags (Alpha158 ROC family) ---
    "ret_2", "ret_3", "ret_30", "ret_120",
    # --- volatility at other horizons (STD family) ---
    "volatility_5", "volatility_10", "volatility_60",
    # --- price position within its own range (Alpha158 IMAX / IMIN family) ---
    "max_gap_20", "min_gap_20", "max_gap_60", "min_gap_60",
    # --- trend persistence: how much of the window's move is one-directional ---
    "trend_consistency_20",
    # --- volume and money-flow shape (VMA / VSTD / WVMA family) ---
    "volume_ratio_5", "volume_ratio_60", "volume_volatility_20",
    "amount_ratio_20", "turnover_ratio_20",
    # --- intraday path: where the close sits relative to open, and gap behaviour ---
    "overnight_gap", "upper_shadow", "lower_shadow",
    # --- risk-adjusted momentum, the classic Alpha158 shape ---
    "return_risk_20", "return_risk_60",
]

#: The name the frozen fifteen keep. ``FEATURES`` stays as the default so any
#: code path that has not been taught about feature sets keeps reproducing the
#: phase-one behaviour exactly.
FEATURES = BASE_FEATURES

FEATURE_SETS = {"base": BASE_FEATURES, "extended": BASE_FEATURES + EXTENDED_FEATURES}


def resolve_feature_set(name: str | list[str] | tuple[str, ...] | None) -> tuple[str, list[str]]:
    """Map a configured feature-set selector to a stable label and column list.

    The selector may be a set name, an explicit column list, or a label this
    function previously produced — that last case matters because the label is
    written into a run's frozen settings and read back later to score with the
    same columns. A label that could not be fed back in would make those
    settings write-only.

    A named set keeps its name as the label. An explicit list gets ``columns:``
    followed by the columns in the order given — order is part of the identity
    here, because a positional estimator scores a reordered frame as noise.
    """
    if name is None:
        return "base", list(BASE_FEATURES)
    if isinstance(name, (list, tuple)):
        return _label_for([str(column) for column in name])
    text = str(name).strip()
    key = text.lower()
    if key in FEATURE_SETS:
        return key, list(FEATURE_SETS[key])
    # A label this module produced for an explicit list.
    if key.startswith("columns:"):
        return _label_for([part for part in text.split(":", 1)[1].split(",") if part])
    # A bare comma-separated list, e.g. hand-written into a study script.
    if "," in text:
        return _label_for([part.strip() for part in text.split(",") if part.strip()])
    raise ValueError(f"未知特征集：{name}；可选 {sorted(FEATURE_SETS)}")


def _label_for(columns: list[str]) -> tuple[str, list[str]]:
    if not columns:
        raise ValueError("特征列表不能为空。")
    unknown = [column for column in columns if column not in FEATURE_SETS["extended"]]
    if unknown:
        raise ValueError(f"未知特征：{sorted(unknown)}")
    label = "columns:" + ",".join(columns)
    return label, columns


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


def build_features(panel: pd.DataFrame, feature_set: str | list[str] | None = None) -> pd.DataFrame:
    """Only backward-looking data; the newest date does not need a target.

    ``feature_set`` selects which columns are required to be non-null before a
    row is considered usable. Every column in the extended set is computed
    unconditionally — the parameter decides what is *required*, not what is
    *calculated* — so a row dropped by the extended set is dropped because a
    feature it needs does not exist yet, not because of which set was asked for.
    """
    if panel.empty:
        raise ValueError("行情数据为空。")
    _, required = resolve_feature_set(feature_set)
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
        _extended_features(frame, close, volume, one)
        frame["symbol"] = symbol
        frame["date"] = dates
        # A suspended stock can have stale prices and zero volume. Do not create
        # new candidates from it, while execution still retains existing holdings.
        ready = available & (volume > 0)
        if "tradestatus" in frame:
            ready &= pd.to_numeric(frame["tradestatus"], errors="coerce").fillna(1).ne(0)
        pieces.append(frame.loc[ready].reset_index(drop=True))
    data = pd.concat(pieces, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    return data.dropna(subset=required).sort_values(["date", "symbol"]).reset_index(drop=True)


def _extended_features(frame: pd.DataFrame, close: pd.Series, volume: pd.Series,
                       one: pd.Series) -> None:
    """Compute the extended columns in place on one symbol's reindexed frame.

    Split out of :func:`build_features` because the base fifteen are frozen and
    reviewed; keeping the additions in one function makes it easy to see that
    nothing here touches them. Every statistic is backward-looking and uses the
    session-counted grid, never a row count.
    """
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    opening = pd.to_numeric(frame["open"], errors="coerce")
    # ``frame.get`` would return the NaN default for an absent column, which is
    # a float, not a Series; ask explicitly so the fallback path is reachable.
    amount = pd.to_numeric(frame["amount"], errors="coerce") if "amount" in frame else None
    turnover = pd.to_numeric(frame["turnover"], errors="coerce") if "turnover" in frame else None

    # Momentum at intermediate lags.
    for window in (2, 3, 30, 120):
        frame[f"ret_{window}"] = close.pct_change(window, fill_method=None)

    # Volatility at other horizons.
    for window in (5, 10, 60):
        frame[f"volatility_{window}"] = one.rolling(window, min_periods=window).std()

    # Position within the trailing range. A flat window (all highs equal) gives
    # a zero denominator; 0.5 says "no information", matching close_location.
    for window in (20, 60):
        roll_high = high.rolling(window, min_periods=window).max()
        roll_low = low.rolling(window, min_periods=window).min()
        frame[f"max_gap_{window}"] = (close / roll_high.replace(0, np.nan) - 1)
        frame[f"min_gap_{window}"] = (close / roll_low.replace(0, np.nan) - 1)

    # Trend persistence: the share of the last 20 one-day moves that agree with
    # the sign of the 20-day move. Near 1 means a clean trend, near 0.5 chop.
    direction = np.sign(one)
    frame["trend_consistency_20"] = direction.rolling(20, min_periods=20).mean().abs()

    # Volume and money-flow shape.
    frame["volume_ratio_5"] = volume / volume.rolling(5, min_periods=5).mean().replace(0, np.nan)
    frame["volume_ratio_60"] = volume / volume.rolling(60, min_periods=60).mean().replace(0, np.nan)
    frame["volume_volatility_20"] = (volume.pct_change(fill_method=None)
                                     .rolling(20, min_periods=20).std())
    if amount is not None and amount.notna().any():
        frame["amount_ratio_20"] = amount / amount.rolling(20, min_periods=20).mean().replace(0, np.nan)
    else:
        # Older or partial downloads may not carry amount. Rather than dropping
        # every row through the required-column filter, fall back to the value
        # proxy that is always present: price times volume.
        proxy = (close * volume).replace(0, np.nan)
        frame["amount_ratio_20"] = proxy / proxy.rolling(20, min_periods=20).mean().replace(0, np.nan)
    if turnover is not None and turnover.notna().any():
        frame["turnover_ratio_20"] = turnover / turnover.rolling(20, min_periods=20).mean().replace(0, np.nan)
    else:
        frame["turnover_ratio_20"] = frame["volume_ratio_20"]

    # Intraday path.
    frame["overnight_gap"] = opening / close.shift(1).replace(0, np.nan) - 1
    span = (high - low).replace(0, np.nan)
    frame["upper_shadow"] = (high - np.maximum(opening, close)) / span
    frame["lower_shadow"] = (np.minimum(opening, close) - low) / span

    # Risk-adjusted momentum.
    for window in (20, 60):
        volatility = one.rolling(window, min_periods=window).std().replace(0, np.nan)
        frame[f"return_risk_{window}"] = close.pct_change(window, fill_method=None) / volatility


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


def build_dataset(panel: pd.DataFrame, horizon: int = 5, features: pd.DataFrame | None = None,
                  feature_set: str | list[str] | None = None) -> pd.DataFrame:
    data = build_features(panel, feature_set=feature_set) if features is None else features.copy()
    # Return feature-ready rows even when the future is unknown. Train filters
    # labels; inference is never allowed to depend on their availability.
    return data.merge(build_labels(panel, horizon), on=["date", "symbol"], how="left", validate="one_to_one")
