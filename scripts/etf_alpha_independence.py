"""Are the 55 ETF pool passers independent bets, or one bet wearing 55 masks?

The fourth ETF report (``reports/ETF_POOL_RESULT.md``) ended on a question it
could not answer with the numbers it had: the 55 experiments that cleared the
gate sit on only 26 funds, and those 26 funds resolve to 2.30 independent price
directions. So the pass may be several models discovering several edges, or one
style bet that every model happens to be long. This script answers that from the
stored artifacts alone. It trains nothing, writes nothing outside
``outputs/etf/independence/``, and touches no parameter of any experiment.

Why excess and not raw return
-----------------------------
Two experiments on two different funds will agree on raw return simply because
both were in the market on the same rising days. That is not a shared edge, it
is a shared beta. A shared *edge* would show up as agreement in what each model
did differently from its own buy-and-hold, i.e. in ``net_return -
benchmark_net_return``. So the primary object here is the daily excess series,
and the informative comparison is excess correlation against raw correlation:
if excess is as correlated as raw, the models are not making different
judgements.

What "one bet" would look like, and what is held constant
---------------------------------------------------------
The stop rule counted passers (55) and compared them with random draws of the
same number of *instruments*. That null answers "is this subset of funds
concentrated"; it does not answer "are these 55 experiments one bet", because
an experiment is not an instrument and its excess is not its price. So the null
here is built at the experiment level: draw 55 of the 275 non-passers and
compute the same statistics on their excess series.

The method for turning a correlation matrix into a count of independent
directions is deliberately the *same* one already used in
``etf_pool_study.effective_clusters`` and ``regrade_etf_excess.clusters``: the
participation ratio of the positive eigenvalues of the correlation matrix,
``(sum lambda)^2 / sum lambda^2``. It is applied here to experiment excess
series rather than instrument price series, so the resulting numbers are not on
the same scale as the reported 2.303. What is held constant is the estimator.

A null that only removes the pass/fail label is not enough
----------------------------------------------------------
The gate keeps experiments whose excess is positive. If profit in this design
comes from one channel, then any group selected on profit will look
concentrated, passers or not. So the null is reported in two flavours: an
unconditional draw of 55 non-passers, and the *whole* set of non-passers that
also had positive excess (52 of them). If the passers look no more concentrated
than the profitable non-passers, the concentration is a property of the design,
not evidence that the 55 found the same edge.

What the design actually trades
-------------------------------
``simulate_portfolio`` runs a single instrument at ``top_k=1, max_weight=1``,
so the position is 0 or 1 and the benchmark is the same fund bought and held.
The stored columns confirm it to a few basis points: ``net_return`` equals
``holdings * benchmark_net_return`` on every day except rebalance days, where
the difference is the trading cost. Everything else in this file follows from
that identity:

    excess = (holdings - 1) * benchmark + execution_residual

which says the excess of this design *is* a timing payoff — it is what the
account avoided losing by being flat, minus what it failed to gain by being
flat — and that "stock selection" is not available to it. The report's earlier
hypothesis ("is the predictive power just style exposure?") is therefore tested
in the only form this design can express: is the timing payoff real, and is it
the same timing across experiments.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quant_stock.data import PROJECT_ROOT as ROOT  # noqa: E402
from quant_stock.etf import ETF_RAW_DIR  # noqa: E402

OUT = ROOT / "outputs" / "etf" / "independence"
REGRADE_TABLE = ROOT / "outputs" / "etf" / "regrade" / "corrected_experiments.csv"
POOL_OUTPUT = ROOT / "outputs" / "etf" / "pool"
TRADING_DAYS = 244

#: The four conditions the corrected regrade applies, written out again rather
#: than imported so a later edit to the gate cannot silently change who counts
#: as a passer in this analysis.
PASSER_RULE = ("strategy_sharpe_no_risk_free", "corrected_compounded_excess",
               "fold_count", "rank_ic")

#: Families named in ``reports/ETF_POOL_RESULT.md`` as visibly clustered.
FAMILIES = {
    "创业板/深证": ["159901", "159903", "159908", "159949", "159967"],
    "医药": ["159929", "159938", "512170"],
    "军工": ["512660", "512710"],
    "消费酒": ["510630", "512690"],
}


def load_experiments() -> pd.DataFrame:
    """Every pool experiment with a corrected verdict and its artifact path."""
    table = pd.read_csv(REGRADE_TABLE, dtype={"symbol": str})
    pool = table[table["track"] == "pool"].copy().reset_index(drop=True)
    pool["passes"] = ((pool["strategy_sharpe_no_risk_free"] > 0)
                      & (pool["corrected_compounded_excess"] > 0)
                      & (pool["fold_count"] >= 12)
                      & (pool["rank_ic"] > 0))
    return pool


def artifact_dir(symbol: str, experiment_id: str) -> Path | None:
    candidates = [path for path in (POOL_OUTPUT / symbol / "experiments" / experiment_id).glob("*")
                  if (path / "result.json").exists() and (path / "daily_returns.csv").exists()]
    return candidates[0] if len(candidates) == 1 else None


def load_daily(pool: pd.DataFrame) -> tuple[dict[int, pd.DataFrame], list[str]]:
    """Daily strategy/benchmark/holdings series for every experiment, by row id."""
    frames, missing = {}, []
    for row, record in pool.iterrows():
        path = artifact_dir(record["symbol"], record["experiment_id"])
        if path is None:
            missing.append(f"{record['symbol']}/{record['experiment_id']}")
            continue
        frame = pd.read_csv(path / "daily_returns.csv", encoding="utf-8-sig",
                            usecols=["date", "net_return", "benchmark_net_return",
                                     "holdings", "trading_cost"])
        frame["date"] = pd.to_datetime(frame["date"])
        frames[row] = frame.set_index("date").sort_index()
    return frames, missing


def panel(frames: dict[int, pd.DataFrame], idx: list[int], column: str) -> pd.DataFrame:
    """One column per experiment, aligned on dates. Intersection only."""
    data = pd.DataFrame({i: frames[i][column].astype(float) for i in idx})
    return data.dropna(how="all")


def excess_panel(frames: dict[int, pd.DataFrame], idx: list[int]) -> pd.DataFrame:
    net = panel(frames, idx, "net_return")
    benchmark = panel(frames, idx, "benchmark_net_return")
    dates = net.index.intersection(benchmark.index)
    return (net.loc[dates] - benchmark.loc[dates]).dropna(how="all")


def correlation(columns: np.ndarray) -> np.ndarray:
    """Correlation matrix from pre-standardised columns (ddof cancels)."""
    return columns.T @ columns / columns.shape[0]


def standardise(matrix: np.ndarray) -> np.ndarray:
    centred = matrix - matrix.mean(axis=0)
    scale = centred.std(axis=0)
    scale[scale == 0] = np.inf  # a flat column cannot correlate; caller drops it
    return centred / scale


def direction_stats(correlation_matrix: np.ndarray) -> dict:
    """PC1 share, top-3 share, and effective directions of a correlation matrix.

    The last figure is the participation ratio used by
    ``etf_pool_study.effective_clusters``, so the two analyses share an
    estimator even though they are applied to different objects.
    """
    values = np.linalg.eigvalsh(correlation_matrix)[::-1]
    values = values[values > 0]
    count = correlation_matrix.shape[0]
    upper = np.triu_indices(count, 1)
    return {
        "series": int(count),
        "pc1_share": float(values[0] / count),
        "top3_share": float(values[:3].sum() / count),
        "effective_directions": float(values.sum() ** 2 / (values ** 2).sum()),
        "mean_pair_correlation": float(correlation_matrix[upper].mean()),
        "eigenvalues_top8": [round(float(v), 4) for v in values[:8]],
    }


def pair_table(frames: dict[int, pd.DataFrame], pool: pd.DataFrame,
               idx: list[int]) -> pd.DataFrame:
    """Pairwise raw/excess/holdings/benchmark correlations with overlap sizes."""
    net = panel(frames, idx, "net_return")
    benchmark = panel(frames, idx, "benchmark_net_return")
    holdings = panel(frames, idx, "holdings")
    excess = net - benchmark
    raw_corr, excess_corr = net.corr(), excess.corr()
    holding_corr, benchmark_corr = holdings.corr(), benchmark.corr()
    rows = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            ia, ib = idx[a], idx[b]
            overlap = int(net[[ia, ib]].dropna().shape[0])
            rows.append({
                "symbol_a": pool.loc[ia, "symbol"], "experiment_a": pool.loc[ia, "experiment_id"],
                "symbol_b": pool.loc[ib, "symbol"], "experiment_b": pool.loc[ib, "experiment_id"],
                "same_symbol": bool(pool.loc[ia, "symbol"] == pool.loc[ib, "symbol"]),
                "same_experiment": bool(pool.loc[ia, "experiment_id"] == pool.loc[ib, "experiment_id"]),
                "overlap_days": overlap,
                "raw_correlation": float(raw_corr.loc[ia, ib]),
                "excess_correlation": float(excess_corr.loc[ia, ib]),
                "holdings_correlation": float(holding_corr.loc[ia, ib]),
                "benchmark_correlation": float(benchmark_corr.loc[ia, ib]),
            })
    return pd.DataFrame(rows)


def null_draws(z: np.ndarray, size: int, draws: int, seed: int) -> pd.DataFrame:
    """Draw ``size`` series without replacement and score the correlation matrix."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(draws):
        pick = rng.choice(z.shape[1], size=size, replace=False)
        rows.append(direction_stats(correlation(z[:, pick])))
    return pd.DataFrame(rows)


def block_bootstrap(z: np.ndarray, blocks: int, block_length: int, seed: int) -> pd.DataFrame:
    """Moving-block bootstrap over dates, for the sampling error of the statistics."""
    rng = np.random.default_rng(seed)
    n = z.shape[0]
    rows = []
    for _ in range(blocks):
        starts = rng.integers(0, n - block_length + 1, size=int(np.ceil(n / block_length)))
        index = np.concatenate([np.arange(s, s + block_length) for s in starts])[:n]
        rows.append(direction_stats(correlation(z[index])))
    return pd.DataFrame(rows)


def nw_ols(y: np.ndarray, X: np.ndarray, lags: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """OLS with Newey-West standard errors. Positions persist across rebalances."""
    xtx_inv = np.linalg.inv(X.T @ X)
    coefficients = xtx_inv @ X.T @ y
    residual = y - X @ coefficients
    n = len(y)
    meat = (X * (residual ** 2)[:, None]).T @ X
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        left = X[lag:] * residual[lag:, None]
        right = X[:-lag] * residual[:-lag, None]
        gamma = left.T @ right
        meat += weight * (gamma + gamma.T)
    covariance = xtx_inv @ meat @ xtx_inv
    return coefficients, np.sqrt(np.diag(covariance))


def sign_test_p(positive: int, total: int) -> float:
    """Two-sided binomial p under 0.5, computed exactly enough for n <= 55."""
    if total == 0:
        return float("nan")
    tail = sum(math.comb(total, k) for k in range(positive, total + 1)) / 2.0 ** total
    return float(min(1.0, 2 * tail))


def timing_test(frames: dict[int, pd.DataFrame], pool: pd.DataFrame, idx: list[int],
                shifts: int = 999, seed: int = 11) -> pd.DataFrame:
    """Holdings against the benchmark's own sign.

    ``corr(holdings, benchmark) > 0`` means the account held less on falling
    days than on rising ones. The permutation keeps the holdings run-lengths
    intact by circular shift, so it asks whether that alignment beats the same
    position schedule moved to an arbitrary start — not whether a random iid
    series would.

    The correlation is also recomputed on traded days only. Before the first
    non-zero holding the account is mechanically flat, so a benchmark that fell
    during the warm-up would score as "correctly out of the market" without any
    decision having been made.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in idx:
        frame = frames[i]
        holdings = frame["holdings"].astype(float).to_numpy()
        benchmark = frame["benchmark_net_return"].astype(float).to_numpy()
        if holdings.std() == 0:
            continue
        traded = holdings > 0
        first = int(np.argmax(traded)) if traded.any() else 0
        observed = float(np.corrcoef(holdings, benchmark)[0, 1])
        n = len(benchmark)
        null = []
        for shift in rng.integers(20, n - 20, size=shifts):
            null.append(np.corrcoef(np.roll(holdings, int(shift)), benchmark)[0, 1])
        null = np.array(null)
        up, down = benchmark > 0, benchmark <= 0
        # after the first trade, holdings and benchmark are truncated together
        after_h, after_b = holdings[first:], benchmark[first:]
        rows.append({
            "symbol": pool.loc[i, "symbol"], "experiment_id": pool.loc[i, "experiment_id"],
            "corr_holdings_benchmark": observed,
            "corr_after_first_trade": float(np.corrcoef(after_h, after_b)[0, 1])
            if after_h.std() > 0 else float("nan"),
            "first_trade": str(frame.index[first].date()) if traded.any() else None,
            "permutation_p": float((null >= observed).mean()),
            "permutation_z": float((observed - null.mean()) / null.std()),
            "mean_holdings_up_days": float(holdings[up].mean()),
            "mean_holdings_down_days": float(holdings[down].mean()),
            "mean_holdings": float(holdings.mean()),
        })
    return pd.DataFrame(rows)


def instrument_clusters(symbols: list[str], end: pd.Timestamp | None) -> dict:
    """The existing instrument-level cluster count, with an optional date clip.

    This reproduces ``regrade_etf_excess.clusters`` so the number reported in
    ``ETF_POOL_RESULT.md`` can be checked against the data as it stands today.
    """
    prices = {}
    for symbol in symbols:
        path = ETF_RAW_DIR / f"{symbol}_daily.parquet"
        if not path.exists():
            continue
        close = pd.to_numeric(pd.read_parquet(path).set_index("date")["close"],
                              errors="coerce")
        if end is not None:
            close = close[close.index <= end]
        prices[symbol] = close.pct_change()
    matrix = pd.DataFrame(prices).dropna(how="all").dropna(axis=1, how="any")
    if matrix.shape[1] < 2:
        return {"instruments": int(matrix.shape[1]),
                "effective": float(matrix.shape[1])}
    values = np.linalg.eigvalsh(matrix.corr().to_numpy())[::-1]
    values = values[values > 0]
    return {"instruments": int(matrix.shape[1]),
            "effective": float(values.sum() ** 2 / (values ** 2).sum())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=2000, help="null draws")
    parser.add_argument("--bootstrap", type=int, default=400, help="block bootstrap draws")
    parser.add_argument("--block-length", type=int, default=20)
    parser.add_argument("--shifts", type=int, default=999, help="placebo shifts per experiment")
    parser.add_argument("--seed", type=int, default=20261028)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pool = load_experiments()
    frames, missing = load_daily(pool)
    if missing:
        print(f"缺少产物：{missing}", flush=True)
    # Keep the original row index: every table below is keyed by it.
    keep = [i for i in pool.index if i in frames]
    pool = pool.loc[keep]
    frames = {i: frames[i] for i in keep}

    experiment_rows = list(pool.index)
    passers = [i for i in experiment_rows if pool.loc[i, "passes"]]
    others = [i for i in experiment_rows if not pool.loc[i, "passes"]]

    print(f"实验 {len(pool)} 组，通过 {len(passers)} 组，"
          f"标的 {pool['symbol'].nunique()} 只", flush=True)
    assert len(pool) == 330 and len(passers) == 55, "存档与既有报告对不上，先停下"

    # ---- 0. the design identity: net = holdings * benchmark, minus costs ----
    identity_rows = []
    for i in experiment_rows:
        frame = frames[i]
        implied = frame["holdings"].astype(float) * frame["benchmark_net_return"]
        error = (frame["net_return"] - implied).abs()
        identity_rows.append({
            "symbol": pool.loc[i, "symbol"], "experiment_id": pool.loc[i, "experiment_id"],
            "passes": bool(pool.loc[i, "passes"]),
            "mean_abs_error": float(error.mean()), "max_abs_error": float(error.max()),
            "share_days_over_1bp": float((error > 1e-4).mean()),
            "mean_trading_cost": float(frame["trading_cost"].mean()),
            "mean_holdings": float(frame["holdings"].mean()),
        })
    identity = pd.DataFrame(identity_rows)
    identity.to_csv(OUT / "design_identity.csv", index=False, encoding="utf-8-sig")

    # ---- 1. raw against excess correlation ----
    pairs = pair_table(frames, pool, passers)
    pairs.to_csv(OUT / "pair_correlations.csv", index=False, encoding="utf-8-sig")
    overlap_min = int(pairs["overlap_days"].min())
    same = pairs[pairs["same_symbol"]]
    cross = pairs[~pairs["same_symbol"]]

    excess = excess_panel(frames, passers)
    raw = panel(frames, passers, "net_return").loc[excess.index]
    holdings = panel(frames, passers, "holdings").loc[excess.index]
    benchmark = panel(frames, passers, "benchmark_net_return").loc[excess.index]
    degenerate = [column for column in excess.columns if excess[column].std() == 0]
    excess_clean = excess.drop(columns=degenerate)
    raw_clean = raw.drop(columns=degenerate)

    raw_corr_pairs = pairs["raw_correlation"].to_numpy()
    excess_corr_pairs = pairs["excess_correlation"].to_numpy()
    rng = np.random.default_rng(args.seed + 1)
    diff = []
    n_rows = len(excess_clean)
    block = args.block_length
    for _ in range(args.bootstrap):
        starts = rng.integers(0, n_rows - block + 1, size=int(np.ceil(n_rows / block)))
        index = np.concatenate([np.arange(s, s + block) for s in starts])[:n_rows]
        r = raw_clean.iloc[index].corr().to_numpy()[np.triu_indices(raw_clean.shape[1], 1)]
        e = excess_clean.iloc[index].corr().to_numpy()[np.triu_indices(excess_clean.shape[1], 1)]
        diff.append(np.nanmean(e) - np.nanmean(r))
    diff = np.array(diff)

    pair_summary = {
        "pairs": int(len(pairs)),
        "min_overlap_days": overlap_min,
        "raw_mean": float(np.nanmean(raw_corr_pairs)),
        "raw_median": float(np.nanmedian(raw_corr_pairs)),
        "excess_mean": float(np.nanmean(excess_corr_pairs)),
        "excess_median": float(np.nanmedian(excess_corr_pairs)),
        "difference_mean": float(np.nanmean(excess_corr_pairs) - np.nanmean(raw_corr_pairs)),
        "difference_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        "same_symbol_pairs": int(len(same)),
        "same_symbol_raw_mean": float(same["raw_correlation"].mean()),
        "same_symbol_excess_mean": float(same["excess_correlation"].mean()),
        "cross_symbol_pairs": int(len(cross)),
        "cross_symbol_raw_mean": float(cross["raw_correlation"].mean()),
        "cross_symbol_excess_mean": float(cross["excess_correlation"].mean()),
        "degenerate_series": len(degenerate),
    }

    # ---- 2. how much one factor explains ----
    stats = {
        "excess": direction_stats(excess_clean.corr().to_numpy()),
        "raw": direction_stats(raw_clean.corr().to_numpy()),
        "benchmark": direction_stats(benchmark.corr().to_numpy()),
        "holdings": direction_stats(holdings.corr().to_numpy()),
    }
    excess_clean.corr().to_csv(OUT / "passer_excess_correlations.csv", encoding="utf-8-sig")
    raw_clean.corr().to_csv(OUT / "passer_raw_correlations.csv", encoding="utf-8-sig")

    # what the first component actually is. The eigen-decomposition is of the
    # *correlation* matrix, so the scores and the fit live on standardised
    # series; anything else would compute an R2 against the wrong scale.
    values = np.linalg.eigvalsh(excess_clean.corr().to_numpy())[::-1]
    vectors = np.linalg.eigh(excess_clean.corr().to_numpy())[1][:, ::-1]
    z_excess = standardise(excess_clean.to_numpy())
    scores = z_excess @ vectors[:, 0]
    fitted = np.outer(scores, vectors[:, 0])
    residual_share = (z_excess - fitted).var(axis=0) / z_excess.var(axis=0)
    market = benchmark.mean(axis=1).to_numpy()
    timing_term = (-(1 - holdings) * benchmark).mean(axis=1).to_numpy()
    factor_reading = {
        "pc1_share": float(values[0] / len(values)),
        "correlation_with_mean_benchmark": float(np.corrcoef(scores, market)[0, 1]),
        "correlation_with_mean_timing_term": float(np.corrcoef(scores, timing_term)[0, 1]),
        "pc1_r2_median": float(np.median(1 - residual_share)),
        "pc1_r2_min": float(np.min(1 - residual_share)),
        "pc1_r2_max": float(np.max(1 - residual_share)),
        "pc1_loadings_all_positive": bool((vectors[:, 0] > 0).all()
                                          or (vectors[:, 0] < 0).all()),
    }

    # ---- 3. null distribution at the experiment level ----
    universe = excess_panel(frames, others)
    universe = universe.loc[:, universe.std() > 0]
    z_universe = standardise(universe.to_numpy())
    null = null_draws(z_universe, size=len(passers), draws=args.draws, seed=args.seed)
    null.to_csv(OUT / "null_draws.csv", index=False, encoding="utf-8-sig")

    def percentile(column: str, actual: float) -> float:
        return float((null[column] < actual).mean())

    null_summary = {
        "draws": args.draws, "sample_size": len(passers),
        "available_non_passers": int(universe.shape[1]),
        "seed": args.seed,
        "pc1_p05": float(null["pc1_share"].quantile(.05)),
        "pc1_p50": float(null["pc1_share"].quantile(.50)),
        "pc1_p95": float(null["pc1_share"].quantile(.95)),
        "top3_p05": float(null["top3_share"].quantile(.05)),
        "top3_p50": float(null["top3_share"].quantile(.50)),
        "top3_p95": float(null["top3_share"].quantile(.95)),
        "effective_p05": float(null["effective_directions"].quantile(.05)),
        "effective_p50": float(null["effective_directions"].quantile(.50)),
        "effective_p95": float(null["effective_directions"].quantile(.95)),
        "actual_percentile": {
            "pc1_share": percentile("pc1_share", stats["excess"]["pc1_share"]),
            "top3_share": percentile("top3_share", stats["excess"]["top3_share"]),
            "effective_directions": percentile("effective_directions",
                                               stats["excess"]["effective_directions"]),
            "mean_pair_correlation": percentile("mean_pair_correlation",
                                                stats["excess"]["mean_pair_correlation"]),
        },
    }

    # selection-matched control: non-passers that also had positive excess
    profitable_others = [i for i in universe.columns
                         if pool.loc[i, "corrected_compounded_excess"] > 0]
    profitable_panel = universe[profitable_others]
    profitable_panel = profitable_panel.loc[:, profitable_panel.std() > 0]
    selection_control = {
        "n": int(profitable_panel.shape[1]),
        "symbols": int(pool.loc[profitable_panel.columns, "symbol"].nunique()),
        **direction_stats(profitable_panel.corr().to_numpy()),
    }
    # the same size, drawn from the non-passers, for a like-for-like read
    same_size_null = null_draws(z_universe, size=profitable_panel.shape[1],
                                draws=min(args.draws, 1000), seed=args.seed + 2)
    selection_control["null_pc1_p50"] = float(same_size_null["pc1_share"].median())
    selection_control["null_effective_p50"] = float(
        same_size_null["effective_directions"].median())

    # breadth-matched null: 55 non-passers drawn only from the 26 funds that
    # supply the passers' own excess is concentrated partly because they sit on
    # fewer funds. A random 55 covers about 36 funds; the passers cover 26. So
    # the fair question is whether they are more concentrated than *any* 55
    # experiments on the same 26 funds. If not, the concentration is a property
    # of the pool's breadth, not of what the passers found.
    passer_symbols_set = set(pool.loc[passers, "symbol"])
    same_fund_others = [i for i in universe.columns
                        if pool.loc[i, "symbol"] in passer_symbols_set]
    breadth = {
        "same_fund_non_passers": int(len(same_fund_others)),
        "passer_symbols": int(len(passer_symbols_set)),
    }
    if len(same_fund_others) >= len(passers):
        matched = null_draws(standardise(universe[same_fund_others].to_numpy()),
                             size=len(passers), draws=min(args.draws, 1000),
                             seed=args.seed + 7)
        breadth.update({
            "matched_pc1_p05": float(matched["pc1_share"].quantile(.05)),
            "matched_pc1_p50": float(matched["pc1_share"].quantile(.50)),
            "matched_pc1_p95": float(matched["pc1_share"].quantile(.95)),
            "matched_effective_p05": float(matched["effective_directions"].quantile(.05)),
            "matched_effective_p50": float(matched["effective_directions"].quantile(.50)),
            "matched_effective_p95": float(matched["effective_directions"].quantile(.95)),
            "actual_percentile_pc1": float(
                (matched["pc1_share"] < stats["excess"]["pc1_share"]).mean()),
            "actual_percentile_effective": float(
                (matched["effective_directions"]
                 < stats["excess"]["effective_directions"]).mean()),
        })
    # how many symbols a random 55 of the non-passers covers, for comparison
    rng_cov = np.random.default_rng(args.seed + 8)
    coverage = []
    others_index = list(universe.columns)
    for _ in range(min(args.draws, 500)):
        pick = rng_cov.choice(others_index, size=len(passers), replace=False)
        coverage.append(pool.loc[pick, "symbol"].nunique())
    breadth["random_draw_symbols_median"] = float(np.median(coverage))
    breadth["random_draw_symbols_p05"] = float(np.percentile(coverage, 5))
    breadth["random_draw_symbols_p95"] = float(np.percentile(coverage, 95))

    # sign-flipped null: same 55 drawn at random but each made profitable
    rng = np.random.default_rng(args.seed + 3)
    flipped = []
    means = universe.mean(axis=0).to_numpy()
    for _ in range(min(args.draws, 500)):
        pick = rng.choice(z_universe.shape[1], size=len(passers), replace=False)
        signs = np.where(means[pick] > 0, 1.0, -1.0)
        flipped.append(direction_stats(correlation(z_universe[:, pick] * signs)))
    flipped = pd.DataFrame(flipped)
    flipped_summary = {
        "draws": len(flipped),
        "pc1_p50": float(flipped["pc1_share"].median()),
        "effective_p50": float(flipped["effective_directions"].median()),
        "effective_p05": float(flipped["effective_directions"].quantile(.05)),
        "effective_p95": float(flipped["effective_directions"].quantile(.95)),
    }

    boot = block_bootstrap(standardise(raw_clean.to_numpy()),
                           blocks=args.bootstrap, block_length=block, seed=args.seed + 4)
    boot_excess = block_bootstrap(standardise(excess_clean.to_numpy()),
                                  blocks=args.bootstrap, block_length=block,
                                  seed=args.seed + 5)
    bootstrap = {
        "blocks": args.bootstrap, "block_length": block,
        "excess_pc1_ci95": [float(boot_excess["pc1_share"].quantile(.025)),
                            float(boot_excess["pc1_share"].quantile(.975))],
        "excess_effective_ci95": [float(boot_excess["effective_directions"].quantile(.025)),
                                  float(boot_excess["effective_directions"].quantile(.975))],
        "raw_pc1_ci95": [float(boot["pc1_share"].quantile(.025)),
                         float(boot["pc1_share"].quantile(.975))],
        "raw_effective_ci95": [float(boot["effective_directions"].quantile(.025)),
                               float(boot["effective_directions"].quantile(.975))],
    }

    # ---- 3b. does the composite actually earn anything? ----
    # The passers are not a portfolio; they are 55 independent runs. But if the
    # shared component is a real timing edge, an equal-weight average of them
    # should still beat its own benchmark, with the idiosyncratic noise averaged
    # down. If it does not, the concentration measured above is a description of
    # a common exposure with no average payoff attached.
    composite_rows = []
    for i in passers:
        frame = frames[i]
        composite_rows.append(frame[["net_return", "benchmark_net_return"]])
    dates = composite_rows[0].index
    for part in composite_rows[1:]:
        dates = dates.intersection(part.index)
    composite_net = pd.concat([part.loc[dates, "net_return"] for part in composite_rows],
                              axis=1).mean(axis=1)
    composite_bench = pd.concat([part.loc[dates, "benchmark_net_return"] for part in composite_rows],
                                axis=1).mean(axis=1)
    composite_excess = composite_net - composite_bench
    coef, se = nw_ols(composite_excess.to_numpy(), np.ones((len(composite_excess), 1)))
    # Equal weight per experiment overweights the ChiNext/深证 family (20 of 55
    # experiments on 5 funds). The per-symbol version weights each fund once.
    per_symbol = []
    for symbol, group in pool.loc[passers].groupby("symbol"):
        idx = group.index[:1]
        per_symbol.append(frames[idx[0]].loc[dates, "net_return"]
                          - frames[idx[0]].loc[dates, "benchmark_net_return"])
    symbol_excess = pd.concat(per_symbol, axis=1).mean(axis=1)
    symbol_coef, symbol_se = nw_ols(symbol_excess.to_numpy(),
                                    np.ones((len(symbol_excess), 1)))
    composite = {
        "days": int(len(composite_excess)),
        "annual_net_pct": float(composite_net.mean() * TRADING_DAYS * 100),
        "annual_benchmark_pct": float(composite_bench.mean() * TRADING_DAYS * 100),
        "annual_excess_pct": float(composite_excess.mean() * TRADING_DAYS * 100),
        "excess_t": float(coef[0] / se[0]),
        "daily_vol_pct": float(composite_excess.std() * 100),
        "lag1_autocorrelation": float(composite_excess.autocorr(1)),
        "per_symbol_annual_excess_pct": float(symbol_excess.mean() * TRADING_DAYS * 100),
        "per_symbol_excess_t": float(symbol_coef[0] / symbol_se[0]),
        "per_symbol_vol_pct": float(symbol_excess.std() * 100),
        "years": [],
    }
    for year in sorted(set(composite_excess.index.year)):
        part = composite_excess[composite_excess.index.year == year]
        year_coef, year_se = nw_ols(part.to_numpy(), np.ones((len(part), 1)))
        composite["years"].append({
            "year": int(year), "days": int(len(part)),
            "excess_pct": float(part.mean() * len(part) * 100),
            "t": float(year_coef[0] / year_se[0]),
            "benchmark_pct": float(composite_bench[composite_bench.index.year == year].mean()
                                   * len(part) * 100),
        })

    # ---- 4. families ----
    symbols = pool.loc[passers, "symbol"].to_numpy()
    family_of = {symbol: name for name, members in FAMILIES.items() for symbol in members}
    labels = []
    for _, row in pairs.iterrows():
        fa, fb = family_of.get(row["symbol_a"]), family_of.get(row["symbol_b"])
        if fa and fb and fa == fb:
            labels.append(f"家族内:{fa}")
        elif fa and fb:
            labels.append("家族之间")
        elif fa or fb:
            labels.append("家族对非家族")
        else:
            labels.append("非家族对非家族")
    pairs = pairs.assign(group=labels)
    family_table = (pairs.groupby("group")
                    .agg(pairs=("excess_correlation", "size"),
                         excess_mean=("excess_correlation", "mean"),
                         excess_median=("excess_correlation", "median"),
                         raw_mean=("raw_correlation", "mean"),
                         holdings_mean=("holdings_correlation", "mean"))
                    .reset_index())
    family_table.to_csv(OUT / "family_correlations.csv", index=False, encoding="utf-8-sig")

    # ---- 5. the beta test, in the only form this design allows ----
    regression_rows = []
    for i in passers:
        frame = frames[i]
        y = (frame["net_return"] - frame["benchmark_net_return"]).to_numpy()
        b = frame["benchmark_net_return"].to_numpy()
        X = np.column_stack([np.ones(len(b)), b])
        coef, se = nw_ols(y, X)
        net_coef, net_se = nw_ols(frame["net_return"].to_numpy(), X)
        regression_rows.append({
            "symbol": pool.loc[i, "symbol"], "experiment_id": pool.loc[i, "experiment_id"],
            "excess_alpha_daily": float(coef[0]), "excess_alpha_annual": float(coef[0] * TRADING_DAYS),
            "excess_alpha_t": float(coef[0] / se[0]),
            "excess_beta": float(coef[1]), "excess_beta_t": float(coef[1] / se[1]),
            "net_alpha_annual": float(net_coef[0] * TRADING_DAYS),
            "net_alpha_t": float(net_coef[0] / net_se[0]),
            "net_beta": float(net_coef[1]), "net_beta_t": float(net_coef[1] / net_se[1]),
            "mean_holdings": float(frame["holdings"].mean()),
        })
    regressions = pd.DataFrame(regression_rows)
    regressions.to_csv(OUT / "timing_regressions.csv", index=False, encoding="utf-8-sig")

    placebo = timing_test(frames, pool, passers, shifts=args.shifts, seed=args.seed + 6)
    placebo.to_csv(OUT / "timing_placebo.csv", index=False, encoding="utf-8-sig")

    # ---- 6. where the excess comes from, in dollars of daily return ----
    decomposition_rows = []
    for i in passers:
        frame = frames[i]
        h = frame["holdings"].astype(float).to_numpy()
        b = frame["benchmark_net_return"].to_numpy()
        eps = frame["net_return"].to_numpy() - h * b
        excess_daily = frame["net_return"].to_numpy() - b
        decomposition_rows.append({
            "symbol": pool.loc[i, "symbol"], "experiment_id": pool.loc[i, "experiment_id"],
            "mean_excess": float(excess_daily.mean()),
            "timing_covariance": float(np.cov(h, b)[0, 1]),
            "flat_overweight": float((h.mean() - 1) * b.mean()),
            "execution_residual": float(eps.mean()),
            "share_from_timing": float(np.cov(h, b)[0, 1] / excess_daily.mean())
            if excess_daily.mean() != 0 else float("nan"),
        })
    decomposition = pd.DataFrame(decomposition_rows)
    decomposition.to_csv(OUT / "decomposition.csv", index=False, encoding="utf-8-sig")

    # ---- 6a. is "positive timing" anything more than "positive excess"? ----
    # With a 0/1 position and a benchmark held long, excess = (h-1)*b + residual.
    # So a positive mean excess and a positive corr(h, b) are close to the same
    # statement. If they are, the timing test above is not independent evidence
    # of skill — it is the gate's own pass criterion restated. Measuring the
    # overlap says exactly how much independent content it carries.
    overlap_rows = []
    placebo_by_row = dict(zip(placebo["experiment_id"] + "|" + placebo["symbol"],
                              placebo["corr_holdings_benchmark"]))
    for i in experiment_rows:
        frame = frames[i]
        h = frame["holdings"].astype(float)
        b = frame["benchmark_net_return"]
        key = f"{pool.loc[i, 'experiment_id']}|{pool.loc[i, 'symbol']}"
        if h.std() == 0:
            continue
        overlap_rows.append({
            "passes": bool(pool.loc[i, "passes"]),
            "corr_holdings_benchmark": (placebo_by_row.get(key)
                                        if key in placebo_by_row
                                        else float(np.corrcoef(h, b)[0, 1])),
            "corrected_compounded_excess": float(pool.loc[i, "corrected_compounded_excess"]),
        })
    overlap_table = pd.DataFrame(overlap_rows)
    positive_timing = overlap_table["corr_holdings_benchmark"] > 0
    positive_excess = overlap_table["corrected_compounded_excess"] > 0
    timing_redundancy = {
        "experiments": int(len(overlap_table)),
        "positive_timing": int(positive_timing.sum()),
        "positive_excess": int(positive_excess.sum()),
        "both": int((positive_timing & positive_excess).sum()),
        "timing_only": int((positive_timing & ~positive_excess).sum()),
        "excess_only": int((~positive_timing & positive_excess).sum()),
        "spearman": float(overlap_table["corr_holdings_benchmark"].corr(
            overlap_table["corrected_compounded_excess"], method="spearman")),
    }

    # ---- 6b. how much of the excess series is "flat on average" alone ----
    # excess = -(1-h) * b. Split that into the part that comes from the average
    # flat share, which has nothing to do with timing decisions, and the part
    # that comes from holdings deviating from their own average, which is the
    # only part a timing model can claim.
    variance_rows = []
    for i in passers:
        frame = frames[i]
        h = frame["holdings"].astype(float).to_numpy()
        b = frame["benchmark_net_return"].to_numpy()
        excess_series = frame["net_return"].to_numpy() - b
        flat_component = -(1 - h.mean()) * b
        timing_component = -(h - h.mean()) * b
        total_var = excess_series.var()
        variance_rows.append({
            "symbol": pool.loc[i, "symbol"], "experiment_id": pool.loc[i, "experiment_id"],
            "mean_holdings": float(h.mean()),
            "share_var_flat_component": float(flat_component.var() / total_var),
            "share_var_timing_component": float(timing_component.var() / total_var),
            "share_var_cross": float(2 * np.cov(flat_component, timing_component)[0, 1] / total_var),
            "corr_excess_with_benchmark": float(np.corrcoef(excess_series, b)[0, 1]),
        })
    variance = pd.DataFrame(variance_rows)
    variance.to_csv(OUT / "variance_split.csv", index=False, encoding="utf-8-sig")

    # ---- 7. the flat warm-up is inside the measured excess ----
    warmup_rows = []
    for i in passers:
        frame = frames[i]
        active = frame["holdings"] > 0
        first = frame.index[active][0] if active.any() else frame.index[-1]
        before = frame.loc[frame.index < first]
        after = frame.loc[frame.index >= first]
        to_excess = lambda part: float((1 + part["net_return"]).prod()
                                       / (1 + part["benchmark_net_return"]).prod() - 1)
        warmup_rows.append({
            "symbol": pool.loc[i, "symbol"], "experiment_id": pool.loc[i, "experiment_id"],
            "warmup_days": int(len(before)), "share_of_sample": float(len(before) / len(frame)),
            "warmup_excess": to_excess(before) if len(before) else 0.0,
            "warmup_benchmark": float((1 + before["benchmark_net_return"]).prod() - 1)
            if len(before) else 0.0,
            "post_excess": to_excess(after),
            "total_excess": to_excess(frame),
        })
    warmup = pd.DataFrame(warmup_rows)
    warmup.to_csv(OUT / "warmup.csv", index=False, encoding="utf-8-sig")

    # ---- 8. by calendar year ----
    yearly_rows = []
    for i in passers:
        frame = frames[i]
        years = frame.index.year
        for year in sorted(set(years)):
            part = frame[years == year]
            if part.empty:
                continue
            yearly_rows.append({
                "symbol": pool.loc[i, "symbol"], "experiment_id": pool.loc[i, "experiment_id"],
                "year": int(year),
                "excess": float((1 + part["net_return"]).prod()
                                / (1 + part["benchmark_net_return"]).prod() - 1),
                "benchmark": float((1 + part["benchmark_net_return"]).prod() - 1),
                "mean_holdings": float(part["holdings"].mean()),
            })
    yearly = pd.DataFrame(yearly_rows)
    yearly.to_csv(OUT / "yearly_excess.csv", index=False, encoding="utf-8-sig")
    yearly_summary = (yearly.groupby("year")
                      .agg(experiments=("excess", "size"),
                           excess_mean=("excess", "mean"),
                           excess_median=("excess", "median"),
                           share_positive=("excess", lambda s: float((s > 0).mean())),
                           benchmark_mean=("benchmark", "mean"),
                           holdings_mean=("mean_holdings", "mean"))
                      .reset_index())

    # ---- 9. can the reported 2.303 still be reproduced? ----
    passer_symbols = sorted(pool.loc[passers, "symbol"].unique())
    universe_symbols = sorted(pool["symbol"].unique())
    max_date = max(frame.index.max() for frame in frames.values())
    snapshot = {
        "max_daily_date": str(max_date.date()),
        "passer_clusters_today": instrument_clusters(passer_symbols, None),
        "passer_clusters_clipped": instrument_clusters(passer_symbols, max_date),
        "pool_clusters_today": instrument_clusters(universe_symbols, None),
        "pool_clusters_clipped": instrument_clusters(universe_symbols, max_date),
        "stored": {"passer_clusters": 2.30334409248304, "pool_clusters": 3.9359822527123582,
                   "null_median": 3.7381572088754593, "null_p05": 3.065832997484731,
                   "null_p95": 4.579124268007987},
    }
    # And the repo's own function, called *without* a cut-off. That is deliberate:
    # it is the "unclipped" arm of the comparison, and it is what the published
    # 1.465 came from. The function now takes an optional ``as_of``; calling it
    # bare keeps the old alignment so the one-session effect stays measurable.
    # Reading 2 instruments here is the expected result, not a regression — the
    # clipped number above is the one that matches the archive.
    try:
        spec = importlib.util.spec_from_file_location(
            "regrade_etf_excess", PROJECT_ROOT / "scripts" / "regrade_etf_excess.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        snapshot["regrade_function_unclipped"] = module.clusters(passer_symbols)
        snapshot["regrade_function_clipped"] = module.clusters(
            passer_symbols, as_of=max_date)
    except Exception as exc:  # noqa: BLE001 - a missing module must not hide the numbers
        message = f"无法导入：{type(exc).__name__}: {exc}"
        snapshot["regrade_function_unclipped"] = message
        snapshot["regrade_function_clipped"] = message

    # How much any single session moves the number. Two funds, 510300 and
    # 513050, picked up a 2026-10-28 bar when the data was refreshed after the
    # experiments were run; an unclipped rebuild drops all 56 instruments to
    # those two because only they share that date. Measuring the size of the
    # one-session effect makes clear which of the two numbers is fragile.
    price_end = max(frame.index.max() for frame in frames.values())
    one_day_later = {}
    for symbol in passer_symbols:
        path = ETF_RAW_DIR / f"{symbol}_daily.parquet"
        if not path.exists():
            continue
        close = pd.to_numeric(pd.read_parquet(path).set_index("date")["close"], errors="coerce")
        clipped = close[close.index <= price_end].pct_change()
        later = close[close.index <= price_end + pd.Timedelta(days=1)].pct_change()
        if symbol in ("510300", "513050", "159901"):
            extra = later.index.difference(clipped.index)
            one_day_later[symbol] = {
                "extra_sessions": [str(d.date()) for d in extra],
                "extra_returns": [float(later.loc[d]) for d in extra],
            }
    snapshot["extra_sessions_after_artifact_end"] = one_day_later

    # re-run the instrument-level null at the snapshot date, to check it too
    prices = {}
    for symbol in universe_symbols:
        path = ETF_RAW_DIR / f"{symbol}_daily.parquet"
        if not path.exists():
            continue
        close = pd.to_numeric(pd.read_parquet(path).set_index("date")["close"], errors="coerce")
        prices[symbol] = close[close.index <= max_date].pct_change()
    price_matrix = pd.DataFrame(prices).dropna(how="all").dropna(axis=1, how="any")
    rng = np.random.default_rng(0)
    instrument_null = []
    for _ in range(args.draws):
        pick = rng.choice(price_matrix.columns, size=len(passer_symbols), replace=False)
        values = np.linalg.eigvalsh(price_matrix[pick].corr().to_numpy())[::-1]
        values = values[values > 0]
        instrument_null.append(values.sum() ** 2 / (values ** 2).sum())
    instrument_null = np.array(instrument_null)
    snapshot["instrument_null_recomputed"] = {
        "median": float(np.median(instrument_null)),
        "p05": float(np.percentile(instrument_null, 5)),
        "p95": float(np.percentile(instrument_null, 95)),
        "instruments_used": int(price_matrix.shape[1]),
    }

    # ---- 10. how deep is the redundancy between experiments on one fund ----
    every_excess = excess_panel(frames, experiment_rows)
    every_excess = every_excess.loc[:, every_excess.std() > 0]
    within_symbol = []
    for symbol, group in pool.groupby("symbol"):
        rows = [i for i in group.index if i in every_excess.columns]
        if len(rows) < 2:
            continue
        stats_sym = direction_stats(every_excess[rows].corr().to_numpy())
        within_symbol.append({
            "symbol": symbol, "experiments": int(len(rows)),
            "passes": int(group["passes"].sum()),
            "effective_directions": stats_sym["effective_directions"],
            "pc1_share": stats_sym["pc1_share"],
        })
    within = pd.DataFrame(within_symbol).sort_values("experiments", ascending=False)
    within.to_csv(OUT / "within_symbol.csv", index=False, encoding="utf-8-sig")

    # ---- summary ----
    summary = {
        "experiments": int(len(pool)), "passers": int(len(passers)),
        "passer_symbols": int(pool.loc[passers, "symbol"].nunique()),
        "pair_correlation": pair_summary,
        "directions": stats,
        "pc1_reading": factor_reading,
        "null": null_summary,
        "selection_control": selection_control,
        "breadth_matched_null": breadth,
        "sign_flipped_null": flipped_summary,
        "bootstrap": bootstrap,
        "families": family_table.to_dict(orient="records"),
        "regressions": {
            "excess_beta_median": float(regressions["excess_beta"].median()),
            "excess_beta_min": float(regressions["excess_beta"].min()),
            "excess_beta_max": float(regressions["excess_beta"].max()),
            "excess_beta_t_median": float(regressions["excess_beta_t"].median()),
            "share_beta_t_below_1_645": float((regressions["excess_beta_t"] < -1.645).mean()),
            "excess_alpha_annual_median": float(regressions["excess_alpha_annual"].median()),
            "excess_alpha_t_median": float(regressions["excess_alpha_t"].median()),
            "share_alpha_t_above_1_645": float((regressions["excess_alpha_t"] > 1.645).mean()),
            "net_beta_median": float(regressions["net_beta"].median()),
            "mean_holdings_median": float(regressions["mean_holdings"].median()),
            "net_alpha_t_median": float(regressions["net_alpha_t"].median()),
        },
        "composite": composite,
        "placebo": {
            "experiments": int(len(placebo)),
            "share_p_below_0_05": float((placebo["permutation_p"] < 0.05).mean()),
            "expected_false_positive_rate": 0.05,
            "corr_positive_share": float((placebo["corr_holdings_benchmark"] > 0).mean()),
            "corr_sign_test_p": sign_test_p(int((placebo["corr_holdings_benchmark"] > 0).sum()),
                                            len(placebo)),
            # the same test with each fund counted once, so 159967's five
            # experiments do not count as five independent agreements
            "fund_median_corr": float(
                placebo.groupby("symbol")["corr_holdings_benchmark"].median().median()),
            "funds_positive": int((placebo.groupby("symbol")["corr_holdings_benchmark"]
                                   .median() > 0).sum()),
            "funds_total": int(placebo["symbol"].nunique()),
            "fund_sign_test_p": sign_test_p(
                int((placebo.groupby("symbol")["corr_holdings_benchmark"].median() > 0).sum()),
                int(placebo["symbol"].nunique())),
            "corr_after_first_trade_positive_share": float(
                (placebo["corr_after_first_trade"] > 0).mean()),
            "corr_after_first_trade_median": float(
                placebo["corr_after_first_trade"].median()),
            "holdings_up_mean": float(placebo["mean_holdings_up_days"].mean()),
            "holdings_down_mean": float(placebo["mean_holdings_down_days"].mean()),
            "z_median": float(placebo["permutation_z"].median()),
        },
        "decomposition": {
            "mean_excess_daily": float(decomposition["mean_excess"].mean()),
            "mean_timing_covariance": float(decomposition["timing_covariance"].mean()),
            "mean_flat_overweight": float(decomposition["flat_overweight"].mean()),
            "mean_execution_residual": float(decomposition["execution_residual"].mean()),
            "max_abs_gap": float((decomposition["mean_excess"] - decomposition["timing_covariance"]
                                  - decomposition["flat_overweight"]
                                  - decomposition["execution_residual"]).abs().max()),
            "annual_mean_excess_pct": float(decomposition["mean_excess"].mean() * TRADING_DAYS * 100),
            "annual_timing_covariance_pct": float(decomposition["timing_covariance"].mean()
                                                  * TRADING_DAYS * 100),
            "median_timing_share": float(decomposition["share_from_timing"].median()),
        },
        "timing_redundancy": timing_redundancy,
        "variance_split": {
            "share_flat_component_median": float(variance["share_var_flat_component"].median()),
            "share_timing_component_median": float(variance["share_var_timing_component"].median()),
            "share_cross_median": float(variance["share_var_cross"].median()),
            "corr_excess_benchmark_median": float(
                variance["corr_excess_with_benchmark"].median()),
        },
        "warmup": {
            "days_median": float(warmup["warmup_days"].median()),
            "share_of_sample_median": float(warmup["share_of_sample"].median()),
            "share_positive_warmup_only": float((warmup["warmup_excess"] > 0).mean()),
            "share_warmup_over_half_total": float((warmup["warmup_excess"]
                                                   > 0.5 * warmup["total_excess"]).mean()),
            "total_excess_median": float(warmup["total_excess"].median()),
            "post_excess_median": float(warmup["post_excess"].median()),
        },
        "yearly": yearly_summary.to_dict(orient="records"),
        "within_symbol_median_directions_per_experiment": float(
            (within["effective_directions"] / within["experiments"]).median()),
        "identity": {
            "share_days_over_1bp_median": float(identity["share_days_over_1bp"].median()),
            "mean_abs_error_median": float(identity["mean_abs_error"].median()),
        },
        "snapshot": snapshot,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print("\n=== 超额序列的相关性 ===", flush=True)
    print(f"两两相关（{pair_summary['pairs']} 对，最少重叠 {overlap_min} 日）", flush=True)
    print(f"  原始收益  均值 {pair_summary['raw_mean']:.3f}  中位 {pair_summary['raw_median']:.3f}",
          flush=True)
    print(f"  超额收益  均值 {pair_summary['excess_mean']:.3f}  中位 {pair_summary['excess_median']:.3f}",
          flush=True)
    print(f"  差（超额−原始）{pair_summary['difference_mean']:+.3f}，"
          f"块自助 95% 区间 [{pair_summary['difference_ci95'][0]:+.3f}, "
          f"{pair_summary['difference_ci95'][1]:+.3f}]", flush=True)
    print(f"  同标的内  原始 {pair_summary['same_symbol_raw_mean']:.3f} / "
          f"超额 {pair_summary['same_symbol_excess_mean']:.3f}（{len(same)} 对）", flush=True)
    print(f"  跨标的    原始 {pair_summary['cross_symbol_raw_mean']:.3f} / "
          f"超额 {pair_summary['cross_symbol_excess_mean']:.3f}（{len(cross)} 对）", flush=True)

    print("\n=== 共同因子 ===", flush=True)
    for name in ("excess", "raw", "benchmark", "holdings"):
        s = stats[name]
        print(f"  {name:9s} PC1 {s['pc1_share']:.3f}  前三 {s['top3_share']:.3f}  "
              f"有效方向 {s['effective_directions']:.2f}", flush=True)
    print(f"  PC1 与平均基准相关 {factor_reading['correlation_with_mean_benchmark']:+.3f}；"
          f"与平均择时项相关 {factor_reading['correlation_with_mean_timing_term']:+.3f}", flush=True)

    print("\n=== 零分布（{0} 次抽 {1} 个非通过组）===".format(args.draws, len(passers)), flush=True)
    print(f"  PC1      5%/50%/95% = {null_summary['pc1_p05']:.3f}/"
          f"{null_summary['pc1_p50']:.3f}/{null_summary['pc1_p95']:.3f}"
          f"   实际 {stats['excess']['pc1_share']:.3f}"
          f"   分位 {null_summary['actual_percentile']['pc1_share']:.1%}", flush=True)
    print(f"  有效方向 5%/50%/95% = {null_summary['effective_p05']:.2f}/"
          f"{null_summary['effective_p50']:.2f}/{null_summary['effective_p95']:.2f}"
          f"   实际 {stats['excess']['effective_directions']:.2f}"
          f"   分位 {null_summary['actual_percentile']['effective_directions']:.1%}", flush=True)
    print(f"  选择匹配对照（{selection_control['n']} 个超额为正的非通过组）："
          f"PC1 {selection_control['pc1_share']:.3f}  有效方向 "
          f"{selection_control['effective_directions']:.2f}", flush=True)
    if "matched_pc1_p50" in breadth:
        print(f"  广度匹配对照（只从同 {breadth['passer_symbols']} 只标的的 "
              f"{breadth['same_fund_non_passers']} 个非通过组抽 55）："
              f"PC1 中位 {breadth['matched_pc1_p50']:.3f}"
              f"[{breadth['matched_pc1_p05']:.3f}, {breadth['matched_pc1_p95']:.3f}]  有效方向中位 "
              f"{breadth['matched_effective_p50']:.2f}"
              f"[{breadth['matched_effective_p05']:.2f}, {breadth['matched_effective_p95']:.2f}]"
              f"   实际 PC1 分位 {breadth['actual_percentile_pc1']:.1%}", flush=True)
    print(f"  随机 55 个非通过组覆盖标的数中位 {breadth['random_draw_symbols_median']:.0f} 只，"
          f"通过者 26 只", flush=True)

    print("\n=== 择时检验 ===", flush=True)
    print(f"  超额对自身基准：beta 中位 {summary['regressions']['excess_beta_median']:.3f}"
          f"[{summary['regressions']['excess_beta_min']:.3f}, "
          f"{summary['regressions']['excess_beta_max']:.3f}]，"
          f"t 中位 {summary['regressions']['excess_beta_t_median']:.1f}", flush=True)
    print(f"  alpha 年化中位 {summary['regressions']['excess_alpha_annual_median']*100:.2f}%，"
          f"t 中位 {summary['regressions']['excess_alpha_t_median']:.2f}，"
          f"t>1.645 占 {summary['regressions']['share_alpha_t_above_1_645']:.0%}", flush=True)
    print(f"  置换检验 p<0.05：{summary['placebo']['share_p_below_0_05']:.0%}"
          f"（期望误报 5%）", flush=True)
    c = summary["composite"]
    print(f"  等权合并 55 组：年化超额 {c['annual_excess_pct']:.2f}%，"
          f"NW t {c['excess_t']:.2f}；按标的一只一权重："
          f"{c['per_symbol_annual_excess_pct']:.2f}%，t {c['per_symbol_excess_t']:.2f}",
          flush=True)
    pl = summary["placebo"]
    print(f"  持仓与基准同向的组数 {int((placebo['corr_holdings_benchmark'] > 0).sum())}/"
          f"{len(placebo)}，符号检验 p={pl['corr_sign_test_p']:.1e}"
          f"；按标的去重 {pl['funds_positive']}/{pl['funds_total']}，"
          f"p={pl['fund_sign_test_p']:.1e}", flush=True)
    print(f"  剔除首次开仓前的空仓段后仍同向：{pl['corr_after_first_trade_positive_share']:.0%}"
          f"（中位相关 {pl['corr_after_first_trade_median']:+.3f}）", flush=True)

    tr = summary["timing_redundancy"]
    print(f"  择时与超额的关系（{tr['experiments']} 组）：两者都为正 {tr['both']}，"
          f"仅择时为正 {tr['timing_only']}，仅超额为正 {tr['excess_only']}，"
          f"秩相关 {tr['spearman']:.2f}", flush=True)
    v = summary["variance_split"]
    print(f"  超额方差中：平均空仓贡献 {v['share_flat_component_median']:.1%}，"
          f"择时偏离贡献 {v['share_timing_component_median']:.1%}，"
          f"交叉 {v['share_cross_median']:.1%}", flush=True)

    print("\n=== 超额从哪来（日均） ===", flush=True)
    d = summary["decomposition"]
    print(f"  超额 {d['mean_excess_daily']*1e4:.2f}bp = 择时协方差 "
          f"{d['mean_timing_covariance']*1e4:.2f}bp + 空仓加权 "
          f"{d['mean_flat_overweight']*1e4:.2f}bp + 执行残差 "
          f"{d['mean_execution_residual']*1e4:.2f}bp", flush=True)
    print(f"  年化：超额 {d['annual_mean_excess_pct']:.2f}%，"
          f"其中择时 {d['annual_timing_covariance_pct']:.2f}%", flush=True)

    print("\n=== 2.303 复核 ===", flush=True)
    print(f"  数据截至 {snapshot['max_daily_date']}", flush=True)
    print(f"  按当日数据：通过者 {snapshot['passer_clusters_today']}", flush=True)
    print(f"  截到 {snapshot['max_daily_date']}：通过者 "
          f"{snapshot['passer_clusters_clipped']}", flush=True)
    print(f"  仓库函数（不传截止日）：{snapshot['regrade_function_unclipped']}"
          f"  ← 这是刷新后未截断的对照，2 只属预期", flush=True)
    print(f"  仓库函数（传截止日）：{snapshot['regrade_function_clipped']}"
          f"  ← 应与上一行「截到」一致", flush=True)

    print(f"\n产物目录 {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
