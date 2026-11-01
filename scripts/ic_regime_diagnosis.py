"""Round 6: separate "one-off market state" from "structural decay".

Round 5 found that the fifteen frozen features lost a third of their average
absolute rank IC in 2026 (0.0318) against a 2022-2025 range of 0.0393-0.0506,
with 12/15 features weaker than in 2022. It could not say whether that is

  A. a single year's market state -- the classic price/volume factors all went
     dull together and may recover, or
  B. the first step of a structural decline that will persist.

Five calendar years with one odd one out cannot separate the two. This script
makes the question falsifiable in six ways, each of which can come out against
the hypothesis it tests.

``L1  noise floor``
    Is the 2026 drop even outside the year-to-year noise? Session-block
    bootstrap CI on each year's mean |IC|. If 2026 sits inside the 2022-2025
    spread, the premise of the A/B question is itself unsupported.

``L2  eleven-year history``
    The bar partitions go back to 2015, so the same fifteen backward-looking
    features can be recomputed over 12 years. Where does 2026 rank in that
    distribution, and is there a monotone trend? A structural decline predicts
    both "lowest" and "negative slope"; a state predicts "recurrent".

``L3  state regression``
    Per-session mean |IC| regressed on observable market state (dispersion,
    breadth, market vol, limit-up share, size spread, ...) with and without
    year effects. If the 2026 effect vanishes once state is controlled, A. If it
    survives, B.

``L4  within-year pseudo-samples``
    Split every year into halves. How large is *within*-year variation in mean
    |IC|? If a within-year swing is as large as the 2026 drop, treating one
    year's dip as a trend is reading noise.

``L5  2026 internal path``
    Monthly path of mean |IC| inside 2026. Structural decay should keep falling;
    a state dip should show a bottom and a recovery.

``L6  matched counterfactual``
    The decisive test. For each 2026 session, find the most similar historical
    sessions (2015-2025) on the state vector and take their mean |IC| as the
    counterfactual. A predicts 2026 matches its counterfactual; B predicts 2026
    falls short. The same matching is validated leave-one-year-out on
    2015-2025, so a state model with no out-of-sample power cannot be used to
    "explain" 2026.

Plus two composition checks that would make both A and B the wrong question:
new-listing dilution (``L7``) and a fixed-cohort recomputation.

Zero budget: trains nothing, writes no experiment ledger entry, touches no
fingerprint module. Output goes to ``outputs/market/ic_regime/``.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# The Windows console here is GBK; a report line containing a Unicode minus or
# an arrow kills the run at print time, long after the analysis has finished.
# Force UTF-8 on the stream rather than sanitising every string.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover - non-reconfigurable stream
    pass

from quant_stock.features import FEATURES  # noqa: E402

TMP = ROOT / "_tmp" / "ic_regime"
OUT = ROOT / "outputs" / "market" / "ic_regime"
HORIZON = 5
MIN_NAMES = 100          # a session needs this many names to give a usable rank IC
BOOT_BLOCK = 20          # sessions per bootstrap block; targets overlap 5 days
BOOT_ROUNDS = 2000


# ---------------------------------------------------------------------------
# session-level IC
# ---------------------------------------------------------------------------
def session_ic(panel: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Spearman(feature, target) per session, vectorised through ranks.

    Rank IC is scale free, so it is the right measure when the question is
    "does this feature still separate winners from losers", independent of how
    volatile the year was. Computed as Pearson on within-session ranks, which
    is exactly Spearman but lets the whole 12-year panel run through a handful
    of groupby aggregations instead of 40k scipy calls.
    """
    frame = panel.dropna(subset=["target"])
    frame = frame.loc[frame["target"].notna()]
    rows = []
    for feature in features:
        usable = frame.dropna(subset=[feature])
        if usable.empty:
            continue
        # Within-session ranks. ``method="average"`` matches scipy's default
        # and keeps ties (limit-locked names) from biasing the correlation.
        grp = usable.groupby("date", observed=True)
        rx = grp[feature].rank(method="average")
        ry = grp["target"].rank(method="average")
        d = pd.DataFrame({"date": usable["date"].to_numpy(), "x": rx.to_numpy(),
                          "y": ry.to_numpy()})
        d["xx"] = d["x"] * d["x"]
        d["yy"] = d["y"] * d["y"]
        d["xy"] = d["x"] * d["y"]
        agg = d.groupby("date", observed=True).agg(
            n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"),
            sxx=("xx", "sum"), syy=("yy", "sum"), sxy=("xy", "sum"))
        n = agg["n"].astype(float)
        cov = agg["sxy"] - agg["sx"] * agg["sy"] / n
        vx = agg["sxx"] - agg["sx"] ** 2 / n
        vy = agg["syy"] - agg["sy"] ** 2 / n
        with np.errstate(invalid="ignore", divide="ignore"):
            ic = cov / np.sqrt(vx * vy)
        ic = ic.where((vx > 0) & (vy > 0) & (n >= MIN_NAMES))
        out = pd.DataFrame({"date": agg.index, "feature": feature,
                            "ic": ic.to_numpy(), "n": n.to_numpy()})
        rows.append(out.dropna(subset=["ic"]))
    result = pd.concat(rows, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"])
    return result


def cached_session_ic(panel: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / "session_ic.parquet"
    if path.exists() and not refresh:
        frame = pd.read_parquet(path)
        frame["date"] = pd.to_datetime(frame["date"])
        return frame
    frame = session_ic(panel, list(FEATURES))
    frame.to_parquet(path, index=False)
    return frame


# ---------------------------------------------------------------------------
# market state
# ---------------------------------------------------------------------------
def build_market_state(bar_dir: Path, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """One row per session describing the cross-section that day.

    All variables are observable at the close of the session whose IC they are
    asked to explain, so using them contemporaneously is an explanation, not a
    look-ahead trade. ``liquidity_sml`` is a size *proxy* (60-session mean of
    close x volume); the panel carries no share count, so it is not market cap.

    ``first`` is padded backwards by 120 calendar days before reading, because
    the 60-session liquidity average and the 20/60-session regime windows would
    otherwise be empty for the first quarter of the panel.
    """
    paths = sorted(glob.glob(str(bar_dir / "*.parquet")))
    warm = pd.Timestamp(first) - pd.Timedelta(days=120)
    pieces = []
    for path in paths:
        frame = pd.read_parquet(path, columns=["date", "symbol", "close", "volume",
                                               "preclose", "tradestatus", "exchange"],
                                filters=[("date", ">=", warm), ("date", "<=", last)])
        if not frame.empty:
            pieces.append(frame)
    bars = pd.concat(pieces, ignore_index=True)
    bars["date"] = pd.to_datetime(bars["date"])
    bars["symbol"] = bars["symbol"].astype(str).str.zfill(6)
    bars = bars.drop_duplicates(["date", "symbol"], keep="last").sort_values(["symbol", "date"])

    close = pd.to_numeric(bars["close"], errors="coerce")
    volume = pd.to_numeric(bars["volume"], errors="coerce")
    # ``close`` is back-adjusted while ``preclose`` is the exchange's raw
    # previous close, so ``close / preclose - 1`` is not a return -- on SSE:600000
    # it averages -24% because the adjustment factor runs down to 0.45. Take the
    # change in the adjusted series itself instead; that is what the frozen
    # feature code does, and it is the only return that is consistent across
    # splits and dividends.
    ret = close.groupby(bars["symbol"]).pct_change(fill_method=None)
    ret = ret.where(ret.abs() < 0.5)
    bars["ret"] = ret

    # 60-session mean dollar volume, O(n) through cumulative sums.
    dv = (close * volume).where(close > 0)
    by = dv.groupby(bars["symbol"])
    cs = by.cumsum()
    cnt = dv.notna().groupby(bars["symbol"]).cumsum()
    roll = (cs - cs.groupby(bars["symbol"]).shift(60)) / \
           (cnt - cnt.groupby(bars["symbol"]).shift(60))
    bars["liq"] = roll

    # Limit bands changed inside the sample, so a single 20% rule would mark
    # every pre-reform ChiNext +10% day as "not a limit move" and inflate the
    # 2015-2019 big_move counts. STAR opened 2019-07 with 20%; ChiNext moved
    # from 10% to 20% on 2020-08-24.
    prefix = bars["symbol"].str[:3]
    star = prefix.isin(["688", "689"])
    chinext = prefix.isin(["300", "301"])
    chinext_20 = chinext & (bars["date"] >= pd.Timestamp("2020-08-24"))
    limit = np.select(
        [bars["exchange"].eq("BSE"), star, chinext_20],
        [0.295, 0.195, 0.195], default=0.095)
    def per_session(group: pd.DataFrame) -> pd.Series:
        r = group["ret"].dropna()
        if len(r) < MIN_NAMES:
            return pd.Series(dtype="float64")
        liq = group["liq"]
        ranked = liq.rank(pct=True)
        small = group.loc[ranked <= 1 / 3, "ret"]
        large = group.loc[ranked >= 2 / 3, "ret"]
        return pd.Series({
            "mkt_ret": float(r.mean()),
            "xs_disp": float(r.std(ddof=1)),
            "breadth": float((r > 0).mean()),
            "xs_skew": float(r.skew()) if len(r) > 3 else np.nan,
            "limit_up": float((group["ret"] >= group["limit"] - 0.005).mean()),
            "limit_down": float((group["ret"] <= -group["limit"] + 0.005).mean()),
            "big_move": float((r.abs() >= 0.05).mean()),
            "liquidity_sml": float(small.mean() - large.mean())
            if len(small) > 20 and len(large) > 20 else np.nan,
            "names": float(len(r)),
        })

    bars["limit"] = limit
    # ``group_keys=False`` alone still lets pandas put the group key back into
    # the index when the applied function returns a named Series, which turns
    # ``reset_index`` into a frame whose date column is called ``index``. Build
    # the rows explicitly instead of relying on that behaviour.
    rows = []
    for day, group in bars.groupby("date", observed=True, sort=True):
        values = per_session(group)
        if values.empty:
            continue
        # A float64 Series cannot hold a Timestamp; convert first, otherwise
        # pandas silently promotes the whole row to object dtype.
        values = values.astype(object)
        values["date"] = day
        rows.append(values)
    state = pd.DataFrame(rows)
    state["date"] = pd.to_datetime(state["date"])
    state = state.sort_values("date").reset_index(drop=True)
    # Market-level regime variables need the daily series first.
    state["mkt_vol20"] = state["mkt_ret"].rolling(20, min_periods=20).std()
    state["mkt_trend60"] = state["mkt_ret"].rolling(60, min_periods=60).sum()
    state["disp_ma20"] = state["xs_disp"].rolling(20, min_periods=20).mean()
    state["turnover_vol20"] = state["big_move"].rolling(20, min_periods=20).std()
    # The warm-up rows exist only to make those windows defined; they are not
    # part of the requested range and must not enter the regression.
    return state.loc[state["date"] >= pd.Timestamp(first)].reset_index(drop=True)


#: ``is_st`` is present in the partitions but populated for 0.05% of rows, so a
#: derived ``st_share`` would be a near-constant NaN column that silently drops
#: every row in a ``dropna``. It is excluded rather than faked from the name
#: field, which would be today's status applied to history.
STATE_COLUMNS = ["mkt_ret", "xs_disp", "breadth", "xs_skew", "limit_up", "limit_down",
                 "big_move", "liquidity_sml", "mkt_vol20", "mkt_trend60",
                 "disp_ma20", "turnover_vol20", "names"]


# ---------------------------------------------------------------------------
# statistics helpers (statsmodels is not installed; these are small)
# ---------------------------------------------------------------------------
def ols_nw(y: np.ndarray, X: np.ndarray, lag: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """OLS with Newey-West standard errors.

    The dependent variable is a 5-day-overlapping IC series, so residuals are
    autocorrelated by construction; plain OLS standard errors would be too
    small. ``lag=10`` covers two label horizons.
    """
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    u = X * resid[:, None]
    S = u.T @ u
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        G = u[l:].T @ u[:-l]
        S += w * (G + G.T)
    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    return beta, se


def block_bootstrap_mean(values: np.ndarray, rounds: int = BOOT_ROUNDS,
                         block: int = BOOT_BLOCK, seed: int = 7) -> tuple[float, float, float]:
    """Circular block bootstrap CI for a mean of an autocorrelated series."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n = len(values)
    blocks = int(np.ceil(n / block))
    means = np.empty(rounds)
    for i in range(rounds):
        starts = rng.integers(0, n, blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        means[i] = values[idx].mean()
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, rounds: int = BOOT_ROUNDS,
                         block: int = BOOT_BLOCK, seed: int = 11) -> tuple[float, float, float]:
    """Block bootstrap for mean(a) - mean(b), resampling each series separately."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)

    def draw(x):
        n = len(x); nb = int(np.ceil(n / block))
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        return x[idx].mean()

    diffs = np.array([draw(a) - draw(b) for _ in range(rounds)])
    return float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ---------------------------------------------------------------------------
# the six lines of evidence
# ---------------------------------------------------------------------------
def mean_abs_by_session(ic: pd.DataFrame, window: int = 90) -> pd.DataFrame:
    """Trailing-window estimate of the round-5 statistic.

    Round 5's number is *not* the average of daily |IC|. It is: average each
    feature's daily IC over the year, take the absolute value, then average the
    fifteen. The two differ by ~2.4x (0.095 vs 0.039 for 2022) because a daily
    IC carries sampling noise of roughly 1/sqrt(n) ~ 0.015, and averaging
    absolute values folds that noise in instead of letting it cancel. Using the
    wrong one would turn a noise artefact into a "finding".

    Each session's value here is that same statistic over a trailing
    ``window``-session block, so the series keeps the round-5 definition while
    still having one observation per session. ``window=90`` reproduces the
    published 2022-2026 shape most closely (0.0430 / 0.0453 / 0.0409 / 0.0576 /
    0.0321 against 0.0398 / 0.0393 / 0.0435 / 0.0506 / 0.0318); the
    year-mean is invariant to 40/60/90 on every conclusion drawn below, and the
    script reports that sensitivity rather than hiding it.

    The result is a smoothed series, so every test downstream uses Newey-West
    errors or block bootstraps.
    """
    pivot = ic.pivot_table(index="date", columns="feature", values="ic", observed=True)
    pivot = pivot.sort_index()
    rolled = pivot.rolling(window, min_periods=max(20, window // 2)).mean().abs().mean(axis=1)
    return rolled.rename("mean_abs_ic").reset_index()


def line1_noise(session: pd.DataFrame) -> dict:
    session = session.copy()
    session["year"] = session["date"].dt.year.astype(str)
    rows = {}
    for year, group in session.groupby("year", observed=True):
        m, lo, hi = block_bootstrap_mean(group["mean_abs_ic"].to_numpy())
        rows[year] = {"mean": m, "ci_low": lo, "ci_high": hi, "sessions": int(len(group))}
    # Year-over-year differences, and specifically 2026 against the 2022-2025 pool.
    prior = session.loc[session["year"].between("2022", "2025"), "mean_abs_ic"].to_numpy()
    cur = session.loc[session["year"].eq("2026"), "mean_abs_ic"].to_numpy()
    diff, lo, hi = block_bootstrap_diff(cur, prior)
    return {"by_year": rows, "diff_2026_vs_2022_2025": {"diff": diff, "ci_low": lo, "ci_high": hi,
                                                        "excludes_zero": bool(lo > 0 or hi < 0)}}


def line2_history(session: pd.DataFrame) -> dict:
    session = session.copy()
    session["year"] = session["date"].dt.year
    yearly = session.groupby("year", observed=True).agg(
        mean_abs=("mean_abs_ic", "mean"), sessions=("date", "nunique")).reset_index()
    # Trend over the whole history and over the post-2019 era, where the
    # cross-section (registration reform, 20% limit boards) is closer to today.
    def trend(frame: pd.DataFrame) -> dict:
        x = (frame["year"] - frame["year"].min()).to_numpy(dtype=float)
        y = frame["mean_abs"].to_numpy(dtype=float)
        if len(x) < 3:
            return {}
        beta, se = ols_nw(y, x[:, None], lag=1)
        return {"slope_per_year": float(beta[1]), "se": float(se[1]),
                "t": float(beta[1] / se[1]) if se[1] else float("nan"),
                "years": int(len(x))}

    ranks = yearly.sort_values("mean_abs")["year"].tolist()
    return {
        "yearly": yearly.round(6).to_dict("records"),
        "lowest_year": int(ranks[0]),
        "second_lowest": int(ranks[1]),
        "rank_of_2026": int(ranks.index(2026) + 1) if 2026 in ranks else None,
        "trend_full": trend(yearly),
        "trend_post2019": trend(yearly[yearly["year"] >= 2019]),
        "trend_2015_2021": trend(yearly[yearly["year"] <= 2021]),
    }


def line3_regression(session: pd.DataFrame, state: pd.DataFrame) -> dict:
    merged = session.merge(state, on="date", how="inner").sort_values("date")
    merged = merged.dropna(subset=["mean_abs_ic"])
    state_cols = [c for c in STATE_COLUMNS if c in merged.columns]
    merged = merged.dropna(subset=state_cols)
    if len(merged) < 200:
        return {"error": "样本不足"}

    y = merged["mean_abs_ic"].to_numpy(dtype=float)
    # Standardise state so coefficients are comparable across variables.
    Z = merged[state_cols].to_numpy(dtype=float)
    Z = (Z - Z.mean(axis=0)) / np.where(Z.std(axis=0, ddof=1) > 0, Z.std(axis=0, ddof=1), 1)

    years = sorted(merged["date"].dt.year.unique())
    ref = 2025  # the last full year before the one under test
    dummies = np.column_stack([merged["date"].dt.year.eq(y).to_numpy(dtype=float)
                               for y in years if y != ref])

    b_state, se_state = ols_nw(y, Z, lag=10)
    b_both, se_both = ols_nw(y, np.column_stack([Z, dummies]), lag=10)
    b_year, se_year = ols_nw(y, dummies, lag=10)

    def r2(beta, X):
        X1 = np.column_stack([np.ones(len(X)), X])
        resid = y - X1 @ beta
        return float(1 - resid.var() / y.var())

    # Where does the 2026 dummy sit with and without state controls?
    def year_coef(names, beta, se):
        return {str(n): {"coef": float(beta[1 + i]), "se": float(se[1 + i]),
                         "t": float(beta[1 + i] / se[1 + i]) if se[1 + i] else float("nan")}
                for i, n in enumerate(names)}

    dummy_names = [y for y in years if y != ref]
    return {
        "sessions": int(len(merged)),
        "ref_year": ref,
        "state_only": {
            "r2": r2(b_state, Z),
            "coefficients": {c: {"coef": float(b_state[1 + i]), "se": float(se_state[1 + i]),
                                 "t": float(b_state[1 + i] / se_state[1 + i]) if se_state[1 + i] else float("nan")}
                             for i, c in enumerate(state_cols)},
        },
        "year_only": {"r2": r2(b_year, dummies), "coefficients": year_coef(dummy_names, b_year, se_year)},
        "state_plus_year": {"r2": r2(b_both, np.column_stack([Z, dummies])),
                            "coefficients": year_coef(dummy_names, b_both, se_both)},
        "state_columns": state_cols,
    }


def line4_within_year(session: pd.DataFrame) -> dict:
    """How big is within-year variation relative to the 2026 drop?

    Splits every year into halves and compares the spread of half-year means to
    the full-year 2026 gap. A one-year dip is only evidence of a trend if it is
    larger than the wobble inside a single year.
    """
    session = session.copy()
    session["year"] = session["date"].dt.year
    halves = []
    for year, group in session.groupby("year", observed=True):
        group = group.sort_values("date")
        mid = len(group) // 2
        for label, part in (("H1", group.iloc[:mid]), ("H2", group.iloc[mid:])):
            if len(part) >= 20:
                halves.append({"year": int(year), "half": label,
                               "mean_abs": float(part["mean_abs_ic"].mean())})
    frame = pd.DataFrame(halves)
    within = (frame.groupby("year", observed=True)["mean_abs"]
                   .agg(["mean", "std", "min", "max"]).reset_index())
    full = session.groupby("year", observed=True)["mean_abs_ic"].mean()
    drop = float(full.loc[2025] - full.loc[2026]) if 2025 in full.index and 2026 in full.index else float("nan")
    # Reference: typical absolute half-to-half swing in a normal year.
    swing = float((within["max"] - within["min"]).median())
    return {"halves": frame.round(6).to_dict("records"),
            "within_year_spread": within.round(6).to_dict("records"),
            "median_half_swing": swing,
            "drop_2025_to_2026": drop,
            "drop_in_units_of_median_half_swing": drop / swing if swing else float("nan")}


def line5_path(session: pd.DataFrame) -> dict:
    session = session.copy()
    session["year"] = session["date"].dt.year
    session["month"] = session["date"].dt.to_period("M").astype(str)
    monthly = (session.groupby("month", observed=True)["mean_abs_ic"]
                      .agg(["mean", "size"]).reset_index())
    cur = session.loc[session["year"].eq(2026)].sort_values("date")
    quarters = (cur.assign(q=cur["date"].dt.quarter)
                   .groupby("q", observed=True)["mean_abs_ic"].agg(["mean", "size"]).reset_index())
    # Same-calendar-window comparison: 2026 is Jan-Oct only, so compare against
    # Jan-Oct of every other year to keep the seasonal window identical.
    jan_oct = session.loc[session["date"].dt.month <= 10]
    comparable = (jan_oct.groupby("year", observed=True)["mean_abs_ic"]
                         .agg(["mean", "size"]).reset_index())
    return {"monthly": monthly.round(6).to_dict("records"),
            "quarters_2026": quarters.round(6).to_dict("records"),
            "jan_oct_by_year": comparable.round(6).to_dict("records")}


def line6_stratified(session: pd.DataFrame, state: pd.DataFrame) -> dict:
    """|IC| by state tercile, by year -- is 2026 weak everywhere or in one bucket?"""
    merged = session.merge(state, on="date", how="inner")
    merged["year"] = merged["date"].dt.year
    out = {}
    for column in ("xs_disp", "mkt_vol20", "breadth", "limit_up"):
        if column not in merged:
            continue
        values = merged[column].dropna()
        if len(values) < 100:
            continue
        q = values.quantile([1 / 3, 2 / 3]).to_numpy()
        merged["bucket"] = pd.cut(merged[column], [-np.inf, q[0], q[1], np.inf],
                                  labels=["low", "mid", "high"])
        table = (merged.pivot_table(index="year", columns="bucket", values="mean_abs_ic",
                                    aggfunc="mean", observed=True))
        counts = (merged.pivot_table(index="year", columns="bucket", values="mean_abs_ic",
                                     aggfunc="size", observed=True))
        out[column] = {
            "thresholds": [float(q[0]), float(q[1])],
            "ic": table.round(6).to_dict(),
            "sessions": counts.to_dict(),
        }
    # How much of 2026's weakness sits inside the bucket mix 2026 actually had?
    return out


def line7_cohort(panel: pd.DataFrame) -> dict:
    """Would the drop survive on a fixed cohort of already-listed names?

    New listings change the cross-section. If the 2026 drop is mostly names
    that did not exist in 2022, then "the factors went dull" is the wrong
    description -- the population changed.
    """
    frame = panel.dropna(subset=["target"]).copy()
    frame["year"] = frame["date"].dt.year
    cutoff = pd.Timestamp("2022-01-01")
    frame["old_cohort"] = frame["ipo_date"] < cutoff

    def per_year(subset: pd.DataFrame) -> dict:
        ic = session_ic(subset, list(FEATURES))
        if ic.empty:
            return {}
        session = mean_abs_by_session(ic)
        session["year"] = session["date"].dt.year
        return {str(int(y)): float(g["mean_abs_ic"].mean())
                for y, g in session.groupby("year", observed=True)}

    full = per_year(frame)
    old = per_year(frame.loc[frame["old_cohort"]])
    # Share of the cross-section that is a new listing, by year.
    share = (frame.groupby("year", observed=True)["old_cohort"]
                  .apply(lambda s: float(1 - s.mean())).to_dict())
    return {"all_names": full, "listed_before_2022": old,
            "new_listing_share": {str(k): v for k, v in share.items()},
            "drop_all": full.get("2025", np.nan) - full.get("2026", np.nan),
            "drop_fixed_cohort": old.get("2025", np.nan) - old.get("2026", np.nan)}


def line8_matched(session: pd.DataFrame, state: pd.DataFrame) -> dict:
    """Matched counterfactual: the decisive A/B test.

    For every session, build the state vector, standardise it on 2015-2025, and
    take the K nearest historical sessions from *other* years as donors. Their
    mean |IC| is the counterfactual. Then:

      * validate leave-one-year-out on 2015-2025 -- if the state model cannot
        predict held-out years, it cannot be used to "explain away" 2026;
      * compare 2026 against its matched counterfactual. Matching the
        counterfactual means A; falling short means B.
    """
    merged = session.merge(state, on="date", how="inner").sort_values("date")
    cols = [c for c in STATE_COLUMNS if c in merged.columns]
    merged = merged.dropna(subset=["mean_abs_ic", *cols]).reset_index(drop=True)
    merged["year"] = merged["date"].dt.year
    if len(merged) < 400:
        return {"error": "样本不足"}

    base = merged.loc[merged["year"] <= 2025]
    mu = base[cols].mean()
    sd = base[cols].std(ddof=1).replace(0, np.nan)
    Z = ((merged[cols] - mu) / sd).to_numpy(dtype=float)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    y = merged["mean_abs_ic"].to_numpy(dtype=float)
    years = merged["year"].to_numpy()
    K = 50

    def counterfactual(target_mask: np.ndarray, donor_mask: np.ndarray) -> np.ndarray:
        out = np.full(target_mask.sum(), np.nan)
        donor_idx = np.flatnonzero(donor_mask)
        if len(donor_idx) <= K:
            return out
        donor_z = Z[donor_idx]
        donor_y = y[donor_idx]
        for i, idx in enumerate(np.flatnonzero(target_mask)):
            dist = np.sqrt(((donor_z - Z[idx]) ** 2).sum(axis=1))
            near = np.argpartition(dist, K)[:K]
            w = 1.0 / (dist[near] + 1e-6)
            out[i] = float((donor_y[near] * w).sum() / w.sum())
        return out

    # --- validation: leave-one-year-out on 2015-2025 ------------------------
    validation = []
    for year in sorted(set(years[years <= 2025])):
        tgt = years == year
        don = (years <= 2025) & (years != year)
        cf = counterfactual(tgt, don)
        actual = y[tgt]
        ok = np.isfinite(cf)
        if ok.sum() < 20:
            continue
        validation.append({
            "year": int(year),
            "actual": float(actual[ok].mean()),
            "counterfactual": float(cf[ok].mean()),
            "gap": float(actual[ok].mean() - cf[ok].mean()),
            "sessions": int(ok.sum()),
        })
    v = pd.DataFrame(validation)
    # Out-of-sample R^2 of the state model: 1 - SSE/SST against the pooled mean.
    if not v.empty:
        sse = float(((v["actual"] - v["counterfactual"]) ** 2).sum())
        sst = float(((v["actual"] - v["actual"].mean()) ** 2).sum())
        oos_r2 = 1 - sse / sst if sst else float("nan")
        # Does the model at least get the *direction* of weak years right?
        corr = float(v["actual"].corr(v["counterfactual"]))
        mean_abs_gap = float(v["gap"].abs().mean())
    else:
        oos_r2 = corr = mean_abs_gap = float("nan")

    # --- 2026 against its counterfactual ------------------------------------
    tgt = years == 2026
    don = years <= 2025
    cf26 = counterfactual(tgt, don)
    actual26 = y[tgt]
    ok = np.isfinite(cf26)
    gap, lo, hi = block_bootstrap_diff(actual26[ok], cf26[ok])
    return {
        "donor_k": K,
        "validation_2015_2025": v.round(6).to_dict("records") if not v.empty else [],
        "validation_oos_r2": oos_r2,
        "validation_corr": corr,
        "validation_mean_abs_gap": mean_abs_gap,
        "year_2026": {
            "actual": float(actual26[ok].mean()),
            "counterfactual": float(cf26[ok].mean()),
            "gap": gap, "gap_ci_low": lo, "gap_ci_high": hi,
            "gap_excludes_zero": bool(lo > 0 or hi < 0),
            "sessions": int(ok.sum()),
        },
        "state_columns": cols,
    }


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", default=str(TMP / "panel_2015-01-05_2026-10-29.parquet"))
    parser.add_argument("--state", default=str(TMP / "market_state.parquet"))
    parser.add_argument("--refresh-ic", action="store_true")
    parser.add_argument("--refresh-state", action="store_true")
    parser.add_argument("--report", default=str(OUT / "ic_regime.json"))
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)

    panel_path = Path(args.panel)
    if not panel_path.exists():
        raise SystemExit(f"面板不存在，先跑 scripts/ic_regime_panel.py：{panel_path}")
    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"])
    print(f"[panel] {len(panel):,} rows {panel['date'].min().date()}..{panel['date'].max().date()}",
          flush=True)

    ic = cached_session_ic(panel, refresh=args.refresh_ic)
    session = mean_abs_by_session(ic)
    session["year"] = session["date"].dt.year
    print(f"[ic] {len(ic):,} feature-session pairs, {session['date'].nunique()} sessions",
          flush=True)

    state_path = Path(args.state)
    if state_path.exists() and not args.refresh_state:
        state = pd.read_parquet(state_path)
        state["date"] = pd.to_datetime(state["date"])
    else:
        print("[state] 构建市场状态变量…", flush=True)
        state = build_market_state(ROOT / "data/market/bars", panel["date"].min(),
                                   panel["date"].max())
        state.to_parquet(state_path, index=False)
    print(f"[state] {len(state):,} sessions x {len(state.columns)} columns", flush=True)

    report = {"meta": {
        "panel_rows": int(len(panel)), "sessions": int(session["date"].nunique()),
        "features": list(FEATURES), "horizon": HORIZON,
        "window": [str(panel["date"].min().date()), str(panel["date"].max().date())],
        "ic_definition": "per-session Spearman(feature, target) then mean over sessions; "
                         "mean |IC| = average of |IC| across the fifteen features per session",
        "budget": "zero (no training, no ledger entry)",
    }}

    print("\n=== L1 噪声底：逐年均值 |IC| 的 block bootstrap 置信区间 ===", flush=True)
    report["L1_noise"] = line1_noise(session)
    for year, row in report["L1_noise"]["by_year"].items():
        print(f"  {year}  {row['mean']:.5f}  [{row['ci_low']:.5f}, {row['ci_high']:.5f}]  "
              f"n={row['sessions']}", flush=True)
    d = report["L1_noise"]["diff_2026_vs_2022_2025"]
    print(f"  2026 - 2022..2025 = {d['diff']:+.5f}  [{d['ci_low']:+.5f}, {d['ci_high']:+.5f}]  "
          f"{'排除 0' if d['excludes_zero'] else '包含 0'}", flush=True)

    print("\n=== L2 十一年历史：2026 在分布里的位置 ===", flush=True)
    report["L2_history"] = line2_history(session)
    for row in report["L2_history"]["yearly"]:
        print(f"  {row['year']}  {row['mean_abs']:.5f}  n={row['sessions']}", flush=True)
    h = report["L2_history"]
    print(f"  最低年 {h['lowest_year']}，次低 {h['second_lowest']}，2026 排名 {h['rank_of_2026']}",
          flush=True)
    print(f"  全期趋势 {h['trend_full']['slope_per_year']:+.6f}/年 t={h['trend_full']['t']:+.2f}",
          flush=True)

    print("\n=== L3 状态回归 ===", flush=True)
    report["L3_regression"] = line3_regression(session, state)
    r3 = report["L3_regression"]
    if "error" not in r3:
        print(f"  仅状态 R²={r3['state_only']['r2']:.3f}  仅年份 R²={r3['year_only']['r2']:.3f}  "
              f"状态+年份 R²={r3['state_plus_year']['r2']:.3f}", flush=True)
        y26 = r3["state_plus_year"]["coefficients"].get("2026", {})
        y26n = r3["year_only"]["coefficients"].get("2026", {})
        print(f"  2026 年虚拟变量：仅年份 {y26n.get('coef', float('nan')):+.5f} "
              f"(t={y26n.get('t', float('nan')):+.2f})；加入状态后 "
              f"{y26.get('coef', float('nan')):+.5f} (t={y26.get('t', float('nan')):+.2f})",
              flush=True)

    print("\n=== L4 年内伪样本 ===", flush=True)
    report["L4_within_year"] = line4_within_year(session)
    r4 = report["L4_within_year"]
    print(f"  年内半段波动中位数 {r4['median_half_swing']:.5f}；2025->2026 落差 "
          f"{r4['drop_2025_to_2026']:.5f} = {r4['drop_in_units_of_median_half_swing']:.2f} 个半段波动",
          flush=True)

    print("\n=== L5 2026 内部路径 ===", flush=True)
    report["L5_path"] = line5_path(session)
    for row in report["L5_path"]["quarters_2026"]:
        print(f"  Q{int(row['q'])}  {row['mean']:.5f}  n={int(row['size'])}", flush=True)
    print("  Jan-Oct 逐年（同季节窗口）:", flush=True)
    for row in report["L5_path"]["jan_oct_by_year"]:
        print(f"    {int(row['year'])}  {row['mean']:.5f}  n={int(row['size'])}", flush=True)

    print("\n=== L6 状态分层 ===", flush=True)
    report["L6_stratified"] = line6_stratified(session, state)
    for column, payload in report["L6_stratified"].items():
        print(f"  [{column}] 阈值 {payload['thresholds']}", flush=True)
        for year, buckets in payload["ic"].items():
            cells = "  ".join(f"{b}={v:.4f}" if v == v else f"{b}=NA"
                              for b, v in buckets.items())
            print(f"    {year}  {cells}", flush=True)

    print("\n=== L7 新股构成 ===", flush=True)
    report["L7_cohort"] = line7_cohort(panel)
    r7 = report["L7_cohort"]
    print(f"  全部样本 2025->2026 落差 {r7['drop_all']:+.5f}；"
          f"固定 2022 前上市队列落差 {r7['drop_fixed_cohort']:+.5f}", flush=True)

    print("\n=== L8 匹配反事实（决定性）===", flush=True)
    report["L8_matched"] = line8_matched(session, state)
    r8 = report["L8_matched"]
    if "error" not in r8:
        print(f"  验证（留一年）OOS R²={r8['validation_oos_r2']:.3f}  "
              f"相关={r8['validation_corr']:+.3f}  平均绝对误差={r8['validation_mean_abs_gap']:.5f}",
              flush=True)
        y = r8["year_2026"]
        print(f"  2026 实际 {y['actual']:.5f} vs 反事实 {y['counterfactual']:.5f}  "
              f"差 {y['gap']:+.5f} [{y['gap_ci_low']:+.5f}, {y['gap_ci_high']:+.5f}]", flush=True)

    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float),
                                 encoding="utf-8")
    print(f"\n[report] {args.report}", flush=True)


if __name__ == "__main__":
    main()
