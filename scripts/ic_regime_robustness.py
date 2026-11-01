"""Round 6 robustness: does the 2026 dip survive the ways it could be an artefact?

The main diagnosis produced a conflict that has to be resolved before any A/B
answer is reported:

  * L3 says the 2026 year effect is -0.0255 (t=-7.8) alone but only -0.0025
    (t=-2.3) once market state is controlled -- i.e. state explains ~90% of it,
    which reads as A.
  * L8 says a matched counterfactual built *from state* predicts 2026 poorly
    (out-of-sample R^2 -0.05) and still leaves a gap of -0.0065 whose interval
    includes zero -- i.e. state does not actually explain it, which reads as
    neither A nor a confirmed B.

A result that flips with the estimator is not a result. Four checks:

``R1  placebo year effects``
    Run the same state-plus-year regression with every year as the reference in
    turn. If controlling for state shrinks *every* year dummy by ~90%, the L3
    shrinkage is mechanical (year dummies and a strongly trending state series
    are collinear) and says nothing about 2026.

``R2  year fixed effects vs year trend``
    Replace the eleven year dummies with a single linear trend plus a 2026
    dummy. Fewer regressors means less collinearity; if the 2026 effect
    reappears, the dummy set was absorbing it.

``R3  within-year state variation``
    Does state explain the variation *inside* 2026, where no year effect can
    help? Fit the state-only model on 2015-2025 and apply it to 2026; report the
    R^2 and whether the model's implied 2026 level matches the actual one.

``R4  how unusual is 2026's state?``
    Distance from each year's state centroid to the 2015-2025 cloud. If 2026's
    state is inside the historical range, "a market state we have seen before"
    is a weaker story than it sounds; if it is far outside, the counterfactual
    is extrapolation and L8 cannot settle anything.

Also reports the metric sensitivity the report promises: the whole L1/L2 answer
under 40/60/90/120-session windows and with the naive daily-|IC| metric, so a
reader can see which conclusions move.

Zero budget.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover
    pass

from ic_regime_diagnosis import (  # noqa: E402
    STATE_COLUMNS, block_bootstrap_mean, mean_abs_by_session, ols_nw,
)

TMP = ROOT / "_tmp" / "ic_regime"
OUT = ROOT / "outputs" / "market" / "ic_regime"


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ic = pd.read_parquet(TMP / "session_ic.parquet")
    ic["date"] = pd.to_datetime(ic["date"])
    state = pd.read_parquet(TMP / "market_state.parquet")
    state["date"] = pd.to_datetime(state["date"])
    return ic, state, mean_abs_by_session(ic)


def design(session: pd.DataFrame, state: pd.DataFrame, year_mode: str,
           ref_year: int) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Build (y, X, names, years) for the requested year specification."""
    merged = session.merge(state, on="date", how="inner").sort_values("date")
    cols = [c for c in STATE_COLUMNS if c in merged.columns]
    merged = merged.dropna(subset=["mean_abs_ic", *cols]).reset_index(drop=True)
    merged["year"] = merged["date"].dt.year
    y = merged["mean_abs_ic"].to_numpy(dtype=float)
    Z = merged[cols].to_numpy(dtype=float)
    Z = (Z - Z.mean(axis=0)) / np.where(Z.std(axis=0, ddof=1) > 0, Z.std(axis=0, ddof=1), 1)

    years = merged["year"].to_numpy()
    if year_mode == "dummies":
        names = [f"year_{int(v)}" for v in sorted(set(years)) if v != ref_year]
        d = np.column_stack([years == v for v in sorted(set(years)) if v != ref_year])
    elif year_mode == "trend_plus_2026":
        t = (years - years.min()).astype(float)
        names = ["trend", "year_2026"]
        d = np.column_stack([t, (years == 2026).astype(float)])
    elif year_mode == "trend_only":
        t = (years - years.min()).astype(float)
        names = ["trend"]
        d = np.column_stack([t])
    else:
        raise ValueError(year_mode)
    return y, Z, names, d, merged


def r1_placebo(ic: pd.DataFrame, state: pd.DataFrame) -> dict:
    """Shrinkage of every year dummy, with and without state, per reference year.

    ``ref_year`` is held out as the baseline, so its own effect is zero by
    construction and only the other eleven are estimated. Running this for each
    reference makes every year's effect observable.
    """
    rows = []
    years = sorted(ic["date"].dt.year.unique())
    for ref in years:
        y, Z, names, d, _ = design(mean_abs_by_session(ic), state, "dummies", ref)
        if len(y) < 200 or d.shape[1] == 0:
            continue
        b_y, se_y = ols_nw(y, d, lag=10)
        b_b, se_b = ols_nw(y, np.column_stack([Z, d]), lag=10)
        for i, name in enumerate(names):
            year = int(name.split("_")[1])
            raw = float(b_y[1 + i])
            adj = float(b_b[1 + d.shape[1] + i])
            rows.append({
                "ref_year": int(ref), "year": year,
                "coef_year_only": raw, "t_year_only": float(b_y[1 + i] / se_y[1 + i]),
                "coef_with_state": adj, "t_with_state": float(b_b[1 + d.shape[1] + i] /
                                                              se_b[1 + d.shape[1] + i]),
                "shrinkage": (1 - adj / raw) if raw else float("nan"),
            })
    frame = pd.DataFrame(rows)
    per_year = (frame.groupby("year", observed=True)
                     .agg(coef_year_only=("coef_year_only", "mean"),
                          coef_with_state=("coef_with_state", "mean"),
                          shrinkage=("shrinkage", "mean"),
                          t_year_only=("t_year_only", "mean"),
                          t_with_state=("t_with_state", "mean"))
                     .reset_index())
    return {"by_reference": frame.round(6).to_dict("records"),
            "per_year": per_year.round(6).to_dict("records")}


def r2_trend(ic: pd.DataFrame, state: pd.DataFrame) -> dict:
    out = {}
    for mode in ("trend_only", "trend_plus_2026"):
        y, Z, names, d, merged = design(mean_abs_by_session(ic), state, mode, 2025)
        b, se = ols_nw(y, d, lag=10)
        b2, se2 = ols_nw(y, np.column_stack([Z, d]), lag=10)
        def pack(beta, sev, offset):
            return {n: {"coef": float(beta[1 + offset + i]), "se": float(sev[1 + offset + i]),
                        "t": float(beta[1 + offset + i] / sev[1 + offset + i])}
                    for i, n in enumerate(names)}
        out[mode] = {"alone": pack(b, se, 0),
                     "with_state": pack(b2, se2, d.shape[1]),
                     "sessions": int(len(y))}
    return out


def r3_within_2026(ic: pd.DataFrame, state: pd.DataFrame) -> dict:
    """Fit state-only on 2015-2025, apply to 2026: does it track 2026's shape?"""
    session = mean_abs_by_session(ic)
    merged = session.merge(state, on="date", how="inner").sort_values("date")
    cols = [c for c in STATE_COLUMNS if c in merged.columns]
    merged = merged.dropna(subset=["mean_abs_ic", *cols]).reset_index(drop=True)
    merged["year"] = merged["date"].dt.year
    train = merged[merged["year"] <= 2025]
    test = merged[merged["year"] == 2026]
    if len(train) < 200 or len(test) < 30:
        return {"error": "样本不足"}
    mu = train[cols].mean()
    sd = train[cols].std(ddof=1).replace(0, np.nan)
    Ztr = ((train[cols] - mu) / sd).to_numpy(dtype=float)
    Zte = ((test[cols] - mu) / sd).to_numpy(dtype=float)
    ytr = train["mean_abs_ic"].to_numpy(dtype=float)
    yte = test["mean_abs_ic"].to_numpy(dtype=float)
    b, se = ols_nw(ytr, Ztr, lag=10)
    pred = np.column_stack([np.ones(len(Zte)), Zte]) @ b
    # Level and shape separately: a model can get the level wrong but the path
    # right, or the reverse.
    resid = yte - pred
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((yte - ytr.mean()) ** 2).sum())
    corr = float(np.corrcoef(yte, pred)[0, 1]) if len(yte) > 2 else float("nan")
    return {
        "train_sessions": int(len(train)), "test_sessions": int(len(test)),
        "actual_mean": float(yte.mean()), "predicted_mean": float(pred.mean()),
        "level_gap": float(yte.mean() - pred.mean()),
        "oos_r2_vs_train_mean": 1 - ss_res / ss_tot if ss_tot else float("nan"),
        "path_corr": corr,
        "residual_mean": float(resid.mean()),
    }


def r4_state_novelty(ic: pd.DataFrame, state: pd.DataFrame) -> dict:
    """Mahalanobis-like distance from each year's state centroid to 2015-2025."""
    session = mean_abs_by_session(ic)
    merged = session.merge(state, on="date", how="inner")
    cols = [c for c in STATE_COLUMNS if c in merged.columns]
    merged = merged.dropna(subset=cols)
    base = merged[merged["date"].dt.year <= 2025]
    mu = base[cols].mean()
    sd = base[cols].std(ddof=1).replace(0, np.nan)
    Z = ((merged[cols] - mu) / sd)
    merged = merged.assign(dist=np.sqrt((Z ** 2).sum(axis=1)))
    rows = []
    for year, group in merged.groupby(merged["date"].dt.year, observed=True):
        rows.append({
            "year": int(year),
            "mean_distance": float(group["dist"].mean()),
            "median_distance": float(group["dist"].median()),
            "p95_distance": float(group["dist"].quantile(0.95)),
            "sessions": int(len(group)),
        })
    base_d = merged.loc[merged["date"].dt.year <= 2025, "dist"]
    cur_d = merged.loc[merged["date"].dt.year == 2026, "dist"]
    # Share of 2026 sessions that lie beyond the 95th percentile of history.
    threshold = float(base_d.quantile(0.95))
    return {"by_year": rows, "history_p95": threshold,
            "share_2026_beyond_history_p95": float((cur_d > threshold).mean())}


def r6_monthly(ic: pd.DataFrame) -> dict:
    """The decisive look: calendar-month statistic, no rolling window at all.

    The yearly average hides the within-year path. If the 2026 weakness were the
    first step of a structural decline, every 2026 month should sit low. If it
    is a state episode, 2026 should contain both very weak and very strong
    months, and the strong ones should rank high against the whole history.
    """
    pivot = ic.pivot_table(index="date", columns="feature", values="ic", observed=True).sort_index()
    monthly = pivot.groupby(pivot.index.to_period("M")).mean().abs().mean(axis=1)
    ranks = monthly.rank(ascending=False)
    rows = []
    for period, value in monthly.items():
        if period.year != 2026:
            continue
        rows.append({"month": str(period), "value": float(value),
                     "rank": int(ranks[period]), "of": int(len(monthly))})
    cur = monthly[monthly.index.year == 2026]
    hist = monthly[monthly.index.year < 2026]
    # Ranks must be taken against the whole history, not within 2026 -- ranking
    # inside the year would report "1st of 10" for the year's own best month.
    cur_ranks = ranks[cur.index]
    return {
        "distribution": {"count": int(len(monthly)), "mean": float(monthly.mean()),
                         "std": float(monthly.std(ddof=1)), "min": float(monthly.min()),
                         "max": float(monthly.max())},
        "2026_months": rows,
        "2026_best_rank": int(cur_ranks.min()),
        "2026_worst_rank": int(cur_ranks.max()),
        "2026_max": float(cur.max()), "2026_min": float(cur.min()),
        "history_months": int(len(hist)),
        "share_of_2026_months_in_history_bottom_quartile":
            float((cur < hist.quantile(0.25)).mean()),
        "share_of_2026_months_in_history_top_quartile":
            float((cur > hist.quantile(0.75)).mean()),
    }


def metric_sensitivity(ic: pd.DataFrame) -> dict:
    """The L1/L2 answer under different windows and under the naive metric."""
    out = {"by_window": {}}
    for window in (40, 60, 90, 120):
        session = mean_abs_by_session(ic, window=window)
        session["year"] = session["date"].dt.year
        yearly = session.groupby("year", observed=True)["mean_abs_ic"].mean()
        ranks = yearly.sort_values()
        out["by_window"][str(window)] = {
            "yearly": {str(int(k)): float(v) for k, v in yearly.items()},
            "lowest_year": int(ranks.index[0]),
            "rank_of_2026": int(list(ranks.index).index(2026) + 1) if 2026 in ranks.index else None,
            "drop_2025_2026": float(yearly.get(2025, np.nan) - yearly.get(2026, np.nan)),
        }
    # The naive metric round 5 did *not* use: average of daily |IC|.
    daily = (ic.assign(a=ic["ic"].abs()).groupby("date", observed=True)["a"].mean()
               .rename("v").reset_index())
    daily["year"] = daily["date"].dt.year
    naive = daily.groupby("year", observed=True)["v"].mean()
    out["naive_daily_abs"] = {str(int(k)): float(v) for k, v in naive.items()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", default=str(OUT / "robustness.json"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    ic, state, session = load()
    report = {}

    print("=== R1 安慰剂：每个年份轮流做基准，看状态控制后的收缩 ===", flush=True)
    report["R1_placebo"] = r1_placebo(ic, state)
    for row in report["R1_placebo"]["per_year"]:
        print(f"  {row['year']}  仅年份 {row['coef_year_only']:+.5f} (t={row['t_year_only']:+.2f})"
              f"  +状态 {row['coef_with_state']:+.5f} (t={row['t_with_state']:+.2f})"
              f"  收缩 {row['shrinkage']:.0%}", flush=True)

    print("\n=== R2 年份虚拟 vs 线性趋势 ===", flush=True)
    report["R2_trend"] = r2_trend(ic, state)
    for mode, payload in report["R2_trend"].items():
        for spec in ("alone", "with_state"):
            cells = "  ".join(f"{k}={v['coef']:+.5f}(t={v['t']:+.2f})"
                              for k, v in payload[spec].items())
            print(f"  {mode:<18} {spec:<10} {cells}", flush=True)

    print("\n=== R3 2026 年内：用 2015-2025 拟合的状态模型外推 ===", flush=True)
    report["R3_within_2026"] = r3_within_2026(ic, state)
    r3 = report["R3_within_2026"]
    if "error" not in r3:
        print(f"  实际 {r3['actual_mean']:.5f}  预测 {r3['predicted_mean']:.5f}  "
              f"水平差 {r3['level_gap']:+.5f}", flush=True)
        print(f"  样本外 R² {r3['oos_r2_vs_train_mean']:+.3f}  路径相关 {r3['path_corr']:+.3f}",
              flush=True)

    print("\n=== R4 2026 的状态有多不寻常 ===", flush=True)
    report["R4_novelty"] = r4_state_novelty(ic, state)
    for row in report["R4_novelty"]["by_year"]:
        print(f"  {row['year']}  平均距离 {row['mean_distance']:.2f}  "
              f"p95 {row['p95_distance']:.2f}", flush=True)
    print(f"  2026 有 {report['R4_novelty']['share_2026_beyond_history_p95']:.1%} 的交易日"
          f"落在历史 p95 之外", flush=True)

    print("\n=== R6 逐月（无滚动窗口）===", flush=True)
    report["R6_monthly"] = r6_monthly(ic)
    r6 = report["R6_monthly"]
    print(f"  历史 {r6['distribution']['count']} 个月，均值 {r6['distribution']['mean']:.4f}，"
          f"标准差 {r6['distribution']['std']:.4f}", flush=True)
    for row in r6["2026_months"]:
        print(f"  {row['month']}  {row['value']:.4f}  排名 {row['rank']}/{row['of']}", flush=True)
    print(f"  2026 最好月份排名 {r6['2026_best_rank']}，最差 {r6['2026_worst_rank']}；"
          f"落在历史下四分位 {r6['share_of_2026_months_in_history_bottom_quartile']:.0%}、"
          f"上四分位 {r6['share_of_2026_months_in_history_top_quartile']:.0%}", flush=True)

    print("\n=== R5 指标口径敏感性 ===", flush=True)
    report["R5_metric"] = metric_sensitivity(ic)
    for window, payload in report["R5_metric"]["by_window"].items():
        print(f"  窗口 {window}: 最低年 {payload['lowest_year']}  2026 排名 "
              f"{payload['rank_of_2026']}  2025->2026 落差 {payload['drop_2025_2026']:+.5f}",
              flush=True)
    naive = report["R5_metric"]["naive_daily_abs"]
    print("  朴素口径（逐日 |IC| 平均）:", {k: round(v, 4) for k, v in naive.items()}, flush=True)

    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float),
                                 encoding="utf-8")
    print(f"\n[report] {args.report}", flush=True)


if __name__ == "__main__":
    main()
