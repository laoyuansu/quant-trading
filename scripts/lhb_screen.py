"""Zero-budget screen: do dragon-tiger disclosures carry anything usable?

The shape of this screen is dictated by the data, not by convenience. The
previous two rounds established two rules that this script obeys:

1. **Judge in portfolio terms, not by correlation.** A correlation measured
   inside a subset the model selected is a selection effect, not a signal
   (round 1: ``ma_gap_20`` showed +0.039 in the top decile and made the
   portfolio worse when used to rank).
2. **Never spend experiment budget on a question that can be answered without
   training.** ``research.py`` reserves budgeted runs for work that changes the
   model; this is a candidate screen, so it trains nothing.

Three questions, in increasing order of how much they ask of the data:

``filter``
    Does dropping disclosed names from the production model's ranking help?
    Requires no coverage, so it is the honest test of "is this a useful
    exclusion".

``score``
    Within disclosed names only, does ranking by a disclosure feature beat
    ranking by the model? Evaluated on sessions with enough names to hold 50.

``orthogonal``
    After removing the frozen fifteen by a per-session cross-sectional
    regression, does a disclosure feature's residual still rank names? This asks
    whether it knows something the model does not.

All three use the same evaluation as ``feature_screen.py`` so the numbers are
comparable to it: hold the 50 highest-scored names, average their ``target``
(already an excess return versus the day's market mean), and report the t
statistic of that daily series.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lhb_features import build_features, feature_names, institutional_net, load_disclosures
from quant_stock.data import PROJECT_ROOT
from quant_stock.features import FEATURES

ROOT = PROJECT_ROOT
OUT = ROOT / "outputs" / "market" / "lhb_screen"
MARKET = ROOT / "outputs" / "market" / "training"


def evaluate(scored: pd.DataFrame, k: int = 50) -> dict:
    """Mean excess return of the top ``k`` names per session, and its t-stat."""
    rows = []
    for _, day in scored.groupby("date", observed=True):
        day = day.dropna(subset=["score", "target"])
        if len(day) < k:
            continue
        rows.append(float(day.nlargest(k, "score")["target"].mean()))
    series = pd.Series(rows, dtype="float64")
    if len(series) < 2 or series.std(ddof=1) == 0:
        return {"excess": float("nan"), "t": float("nan"), "sessions": len(series)}
    stderr = series.std(ddof=1) / np.sqrt(len(series))
    return {"excess": float(series.mean()), "t": float(series.mean() / stderr),
            "sessions": int(len(series))}


def residualise(panel: pd.DataFrame, column: str, base: list[str]) -> pd.Series:
    """Per-session cross-sectional OLS residual, with a small ridge term.

    ``base`` contains nested return windows, so the normal equations are close to
    singular; the ridge keeps the solve stable without materially changing the
    residual.
    """
    residuals = pd.Series(np.nan, index=panel.index, dtype="float64")
    for _, day in panel.groupby("date", observed=True):
        usable = day.dropna(subset=[column, *base])
        if len(usable) < 100:
            continue
        design = np.column_stack([np.ones(len(usable)), usable[base].to_numpy(dtype="float64")])
        values = usable[column].to_numpy(dtype="float64")
        gram = design.T @ design
        gram += np.eye(gram.shape[0]) * 1e-6 * np.trace(gram) / gram.shape[0]
        try:
            coef = np.linalg.solve(gram, design.T @ values)
        except np.linalg.LinAlgError:
            continue
        residuals.loc[usable.index] = values - design @ coef
    return residuals


def load_frozen_features(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """The frozen fifteen as the model actually saw them, from the feature cache.

    ``evaluation_predictions.parquet`` carries only ``date/symbol/score/target``,
    so the orthogonal screen has no feature columns to regress out. Rebuilding
    them with ``build_features`` would work but would also take several minutes
    and risks differing from the cached values; the cache is what training read,
    so it is the authority.
    """
    frames = []
    for path in (ROOT / "data/market/features").glob("*.parquet"):
        frame = pd.read_parquet(path, columns=["date", "symbol", *FEATURES])
        if frame.empty:
            continue
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.loc[(frame["date"] >= start) & (frame["date"] <= end)]
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise RuntimeError("特征缓存里没有落在评估窗口内的数据")
    out = pd.concat(frames, ignore_index=True)
    # The cache keys securities as ``EXCHANGE:CODE``; the panel and the
    # disclosure tables use the bare six-digit code.
    out["symbol"] = out["symbol"].astype(str).str.split(":").str[-1].str.zfill(6)
    return out.drop_duplicates(["date", "symbol"], keep="last")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--run", default="a6e13ad60babda20091e")
    parser.add_argument("--report", default=str(OUT / "lhb_screen.json"))
    args = parser.parse_args()

    run_dir = MARKET / "runs" / args.run
    predictions = pd.read_parquet(run_dir / f"h{args.horizon}" / "evaluation_predictions.parquet",
                                  columns=["date", "symbol", "score", "target"])
    predictions["date"] = pd.to_datetime(predictions["date"])
    predictions["symbol"] = predictions["symbol"].astype(str).str.split(":").str[-1].str.zfill(6)
    predictions = predictions.dropna(subset=["score", "target"])

    disclosures = load_disclosures(ROOT / "data/market/lhb/detail.parquet")
    buy = pd.read_parquet(ROOT / "data/market/lhb/seats_buy.parquet")
    sell = pd.read_parquet(ROOT / "data/market/lhb/seats_sell.parquet")
    seats = institutional_net(buy, sell)
    # The features need each security's own session sequence, which the
    # prediction frame already provides: it holds every scored name on every
    # evaluated session, in the same order the model saw them.
    panel = build_features(predictions, disclosures, seats)
    names = [n for n in feature_names(panel) if panel[n].notna().mean() > 0.5]
    print(f"[panel] {len(panel):,} rows, {panel['symbol'].nunique():,} securities, "
          f"{panel['date'].nunique()} sessions", flush=True)
    print(f"[features] {len(names)}: {names}", flush=True)

    results = []

    baseline = evaluate(panel[["date", "symbol", "score", "target"]])
    print(f"\n[reference] 生产模型 top50 {baseline['excess']:+.2%} "
          f"(t={baseline['t']:+.2f}, {baseline['sessions']} 天)", flush=True)

    # --- question 1: as an exclusion filter ----------------------------------
    print("\n[filter] 剔除上榜股票后再取 top50", flush=True)
    kept = panel[panel["on_lhb"] == 0]
    record = evaluate(kept[["date", "symbol", "score", "target"]])
    record.update({"test": "filter", "feature": "on_lhb==0", "covered": 1.0})
    results.append(record)
    print(f"  {'剔除上榜':26s} top50 {record['excess']:+.2%} (t={record['t']:+.2f}) "
          f"较基准 {record['excess'] - baseline['excess']:+.2%}", flush=True)

    # --- question 2: as a score inside the disclosed subset -------------------
    print("\n[score] 只在上榜股票内部排序（需当日上榜数 >= 50）", flush=True)
    disclosed = panel[panel["on_lhb"] == 1].copy()
    per_day = disclosed.groupby("date").size()
    print(f"  上榜日: {len(per_day)} 天，每日 median={per_day.median():.0f}，"
          f">=50 只的天数: {int((per_day >= 50).sum())}", flush=True)
    for name in names:
        usable = disclosed.dropna(subset=[name]).copy()
        if len(usable) < 2_000 or usable[name].nunique() < 10:
            continue
        usable["score"] = usable.groupby("date")[name].rank(pct=True)
        record = evaluate(usable[["date", "symbol", "score", "target"]])
        record.update({"test": "score", "feature": name,
                       "coverage": float(len(usable) / len(panel))})
        results.append(record)
        print(f"  {name:26s} top50 {record['excess']:+.2%} (t={record['t']:+.2f}) "
              f"{record['sessions']} 天  覆盖 {record['coverage']:.1%}", flush=True)

    # A same-session comparison: inside the disclosed subset, does the model beat
    # the disclosure features? Without it, a positive number above could just be
    # "disclosed names fell and this feature happened to pick the least bad".
    model_in_subset = evaluate(disclosed[["date", "symbol", "score", "target"]])
    print(f"  {'【模型分数，同一子集内】':26s} top50 {model_in_subset['excess']:+.2%} "
          f"(t={model_in_subset['t']:+.2f}) {model_in_subset['sessions']} 天", flush=True)

    # --- question 3: orthogonal to the frozen fifteen ------------------------
    print("\n[orthogonal] 回归掉十五个生产特征后，残差还能排序吗", flush=True)
    frozen = load_frozen_features(panel["date"].min(), panel["date"].max())
    merged = panel.merge(frozen, on=["date", "symbol"], how="inner")
    usable_all = merged.dropna(subset=[*FEATURES])
    print(f"  特征缓存匹配 {len(merged):,} 行，齐全 {len(usable_all):,} 行", flush=True)
    merged = usable_all
    for name in names:
        usable = usable_all.dropna(subset=[name]).copy()
        if len(usable) < 10_000:
            continue
        residual = residualise(usable, name, FEATURES)
        usable = usable.loc[residual.notna()].copy()
        if len(usable) < 10_000:
            continue
        usable["score"] = pd.Series(residual.loc[usable.index].to_numpy(), index=usable.index)
        usable["score"] = usable.groupby("date")["score"].rank(pct=True)
        record = evaluate(usable[["date", "symbol", "score", "target"]])
        record.update({"test": "orthogonal", "feature": name,
                       "coverage": float(len(usable) / len(panel))})
        results.append(record)
        print(f"  {name:26s} top50 {record['excess']:+.2%} (t={record['t']:+.2f}) "
              f"{record['sessions']} 天", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(results)
    frame.to_csv(OUT / "lhb_screen.csv", index=False, encoding="utf-8-sig")
    report = {
        "window": {"start": str(panel["date"].min().date()),
                   "end": str(panel["date"].max().date()),
                   "sessions": int(panel["date"].nunique()), "rows": int(len(panel))},
        "run": args.run, "horizon": args.horizon,
        "reference": {**baseline, "test": "reference", "feature": "生产模型"},
        "model_in_disclosed_subset": model_in_subset,
        "scope": ("零预算龙虎榜筛选：不训练、不写实验账本。三个问题——"
                  "作为剔除过滤器、作为上榜子集内的排序、正交化后是否有增量信息。"),
        "data_note": ("东方财富免费主力资金流只有滚动 121 个交易日、横截面表仅存当日，"
                      "覆盖不了 251 天的评估窗口；龙虎榜自 2004 年起完整可下载。"),
        "candidates": results,
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float),
                                 encoding="utf-8")
    print(f"\n[report] {args.report}", flush=True)


if __name__ == "__main__":
    main()
