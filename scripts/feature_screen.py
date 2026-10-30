"""Zero-budget screen for candidate features at the top of the ranking.

Why this shape
--------------
The previous round ended with a lesson worth encoding in code: a correlation
measured *inside a subset the model selected* is not a signal. ``ma_gap_20``
showed +0.039 with forward return inside the model's own top decile, and
re-ranking by it made the portfolio worse (-1.04% vs -0.57%), not better. The
positive number was a property of the sample, not of the market.

So every candidate here is judged the same way a portfolio would use it:
score the whole market by that feature alone, hold the top 50, and measure the
excess return. If a feature cannot survive that, its correlation inside any
subset is an artefact and this script will not report it as interesting.

Two screens are run, and they answer different questions.

``standalone``
    Each feature used alone as a score, ranked cross-sectionally and evaluated
    over the full out-of-sample window. This is the honest question -- "could
    someone who only had this column have built a portfolio?" -- and it is a
    strict test because no combination is helping.

``orthogonal``
    Each feature's residual after removing the 15 production features by a
    per-session cross-sectional regression, then evaluated the same way. This
    asks whether the feature carries anything the current model cannot already
    see. A feature that scores well standalone but adds nothing here is
    redundant with what is already in ``FEATURES``.

Neither screen trains a model, writes an experiment ledger entry, or touches a
fingerprinted module. ``research.py`` names this path explicitly: new work that
should not consume budget belongs in an independent research script.

Reading the output
------------------
``top50_excess`` is what the 50 highest-scored names earned over the day's
market mean, averaged across sessions; ``t`` is that series' t-statistic. The
bar to clear is not zero -- the production model scores -0.57% with t=-2.96, so
a candidate has to do better than *that* to be worth carrying forward. The
report prints the production number beside every row so the comparison is
explicit rather than remembered.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from candidate_features import add_candidates, candidate_names
from quant_stock.data import PROJECT_ROOT
from quant_stock.features import FEATURES, build_features

ROOT = PROJECT_ROOT
OUT = ROOT / "outputs" / "market" / "feature_screen"
MARKET = ROOT / "outputs" / "market" / "training"

#: Features ``features.py`` already computes but that are not in the frozen
#: fifteen. They cost nothing to evaluate -- the values exist -- so they are the
#: first place to look before inventing anything new.
UNUSED_IN_SOURCE = [
    "ret_2", "ret_3", "ret_30", "ret_120",
    "volatility_5", "volatility_10", "volatility_60",
    "volume_ratio_5", "volume_ratio_60", "volume_volatility_20",
    "max_gap_20", "max_gap_60", "min_gap_20", "min_gap_60",
    "overnight_gap", "upper_shadow", "lower_shadow",
    "trend_consistency_20", "return_risk_20", "return_risk_60",
    "amount_ratio_20", "turnover_ratio_20",
]


def load_panel(start: str, end: str) -> pd.DataFrame:
    """Every stored bar in the window, with features built by the frozen module.

    ``build_features`` is imported rather than reimplemented: a candidate that
    only works because this script computed it differently from production is
    not a candidate.
    """
    frames = []
    for path in sorted((ROOT / "data/market/bars").glob("*.parquet")):
        frame = pd.read_parquet(path)
        if frame.empty:
            continue
        frame = frame.loc[(frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))]
        if frame.empty:
            continue
        frame["date"] = pd.to_datetime(frame["date"])
        frame["symbol"] = frame["security_id"].astype(str).str.split(":").str[-1].str.zfill(6)
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    panel.attrs["market_calendar"] = pd.DatetimeIndex(sorted(panel["date"].unique()))
    return panel


def cross_sectional_rank(frame: pd.DataFrame, column: str) -> pd.Series:
    """Percentile rank within each session.

    Ranking rather than z-scoring keeps the score distribution comparable across
    dates when a feature's scale drifts, and it is what a top-k portfolio
    actually consumes.
    """
    return frame.groupby("date", observed=True)[column].rank(pct=True)


def top50_excess(scored: pd.DataFrame, k: int = 50) -> tuple[float, float, float]:
    rows = []
    for _, day in scored.groupby("date", observed=True):
        day = day.dropna(subset=["score", "target"])
        if len(day) < k:
            continue
        rows.append(float(day.nlargest(k, "score")["target"].mean()))
    series = pd.Series(rows, dtype="float64")
    if len(series) < 2 or series.std(ddof=1) == 0:
        return float("nan"), float("nan"), float("nan")
    stderr = series.std(ddof=1) / np.sqrt(len(series))
    return float(series.mean()), float(series.mean() / stderr), float((series > 0).mean())


def rank_ic(scored: pd.DataFrame) -> tuple[float, float]:
    values = [g["score"].corr(g["target"], method="spearman")
              for _, g in scored.groupby("date", observed=True)
              if len(g) >= 100 and g["score"].nunique() > 1 and g["target"].nunique() > 1]
    series = pd.Series(values, dtype="float64").dropna()
    if len(series) < 2 or series.std(ddof=1) == 0:
        return float("nan"), float("nan")
    return float(series.mean()), float(series.mean() / (series.std(ddof=1) / np.sqrt(len(series))))


def evaluate(panel: pd.DataFrame, scores: pd.Series, label: str) -> dict:
    scored = panel[["date", "symbol", "target"]].copy()
    scored["score"] = scores.to_numpy() if hasattr(scores, "to_numpy") else scores
    excess, t_stat, positive = top50_excess(scored)
    ic, ic_t = rank_ic(scored)
    return {"feature": label, "top50_excess": excess, "top50_t": t_stat,
            "top50_positive": positive, "rank_ic": ic, "rank_ic_t": ic_t}


def residualise(panel: pd.DataFrame, column: str, base: list[str]) -> pd.Series:
    """Residual of ``column`` after a per-session cross-sectional OLS on ``base``.

    Done date by date so the regression cannot pick up market-wide moves, and
    with a small ridge term because ``base`` carries near-collinear columns
    (``ret_5``, ``ret_10``, ``ret_20`` are nested windows) that make the normal
    equations singular otherwise.
    """
    residuals = pd.Series(np.nan, index=panel.index, dtype="float64")
    for _, day in panel.groupby("date", observed=True):
        usable = day.dropna(subset=[column, *base])
        if len(usable) < 100:
            continue
        design = usable[base].to_numpy(dtype="float64")
        design = np.column_stack([np.ones(len(design)), design])
        target = usable[column].to_numpy(dtype="float64")
        gram = design.T @ design
        gram += np.eye(gram.shape[0]) * 1e-6 * np.trace(gram) / gram.shape[0]
        try:
            coef = np.linalg.solve(gram, design.T @ target)
        except np.linalg.LinAlgError:
            continue
        residuals.loc[usable.index] = target - design @ coef
    return residuals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--run", default="a6e13ad60babda20091e",
                        help="market run whose out-of-sample window defines the sample")
    parser.add_argument("--report", default=str(OUT / "feature_screen.json"))
    args = parser.parse_args()

    run_dir = MARKET / "runs" / args.run
    predictions = pd.read_parquet(run_dir / f"h{args.horizon}" / "evaluation_predictions.parquet",
                                  columns=["date", "symbol", "score", "target", "next_return"])
    predictions["date"] = pd.to_datetime(predictions["date"])
    predictions["symbol"] = predictions["symbol"].astype(str).str.split(":").str[-1].str.zfill(6)
    start, end = predictions["date"].min(), predictions["date"].max()
    print(f"[window] {start.date()} – {end.date()}, {predictions['date'].nunique()} sessions", flush=True)

    panel = load_panel(str(start.date()), str(end.date()))
    panel = build_features(panel)
    # Candidate features are added after the frozen module runs, so the module
    # stays untouched and every candidate is a column this script owns.
    panel = add_candidates(panel, list(FEATURES))
    # Restrict to rows the production model actually scored, so every candidate
    # is judged on the same names in the same sessions.
    panel = panel.merge(predictions[["date", "symbol", "target", "score"]], on=["date", "symbol"], how="inner")
    panel = panel.dropna(subset=["target"])
    print(f"[panel] {len(panel):,} rows, {panel['symbol'].nunique():,} securities", flush=True)

    results = []

    # The number to beat, computed the same way as every candidate.
    baseline = evaluate(panel, panel["score"], "【生产模型】")
    results.append({**baseline, "screen": "reference"})
    print(f"[reference] 生产模型 top50 {baseline['top50_excess']:+.2%} "
          f"(t={baseline['top50_t']:+.2f}) IC {baseline['rank_ic']:+.4f}", flush=True)

    invented = candidate_names(panel, list(FEATURES))
    available = [name for name in UNUSED_IN_SOURCE if name in panel.columns] + invented
    missing = sorted(set(UNUSED_IN_SOURCE) - set(panel.columns))
    if missing:
        print(f"[note] features.py 里没有这些列，跳过：{missing}", flush=True)
    print(f"[candidates] {len(available)} = {len(available) - len(invented)} 已算未用"
          f" + {len(invented)} 本脚本新增", flush=True)

    print(f"\n[standalone] {len(available)} candidates, each used alone as the score", flush=True)
    for name in available:
        usable = panel.dropna(subset=[name])
        if len(usable) < 10_000 or usable[name].nunique() < 10:
            continue
        scores = cross_sectional_rank(usable, name)
        record = evaluate(usable, scores, name)
        record["screen"] = "standalone"
        record["coverage"] = float(len(usable) / len(panel))
        results.append(record)
        print(f"  {name:24s} top50 {record['top50_excess']:+.2%} (t={record['top50_t']:+.2f}) "
              f"IC {record['rank_ic']:+.4f} 覆盖 {record['coverage']:.0%}", flush=True)

    print(f"\n[orthogonal] same candidates after removing the frozen fifteen", flush=True)
    for name in available:
        usable = panel.dropna(subset=[name, *FEATURES])
        if len(usable) < 10_000:
            continue
        residual = residualise(usable, name, FEATURES)
        usable = usable.loc[residual.notna()].copy()
        if len(usable) < 10_000 or residual.loc[usable.index].nunique() < 10:
            continue
        scores = pd.Series(residual.loc[usable.index].to_numpy(), index=usable.index)
        scores = scores.groupby(usable["date"]).rank(pct=True)
        record = evaluate(usable, scores, name)
        record["screen"] = "orthogonal"
        record["coverage"] = float(len(usable) / len(panel))
        results.append(record)
        print(f"  {name:24s} top50 {record['top50_excess']:+.2%} (t={record['top50_t']:+.2f}) "
              f"IC {record['rank_ic']:+.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(results)
    frame.to_csv(OUT / "feature_screen.csv", index=False, encoding="utf-8-sig")
    report = {
        "window": {"start": str(start.date()), "end": str(end.date()),
                   "sessions": int(predictions["date"].nunique()), "rows": int(len(panel))},
        "run": args.run, "horizon": args.horizon,
        "scope": ("零预算特征筛选：不训练模型、不写实验账本。每个候选单独作为打分，"
                  "按组合口径（top50 相对当日市场均值的超额）评估，"
                  "而不是在模型选出的子集内看相关——后者是上一轮确认的 selection effect。"),
        "reference": baseline,
        "candidates": results,
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\n[report] {args.report}")


if __name__ == "__main__":
    main()
