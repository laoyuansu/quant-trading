"""Replay the production configuration across earlier years.

Why
---
Rounds 1-3 built a careful case that the production model inverts at the top of
its ranking: the names it likes most earn less than the day's average. Every one
of those measurements, however, sits inside a single 251-session window
(2025-10-09 to 2026-10-21) drawn from 2021-06 onward of available history. Three
rounds of conclusions from 12.5% of the sample is not a basis for deciding
whether to keep spending budget.

Round 3 ended with a hypothesis it could not test: that the negative alpha is a
property of *this market episode* rather than of the method. That hypothesis has
a cheap, decisive test -- run the identical configuration with the evaluation
window ending in earlier years and see whether the sign holds.

What this does not do
---------------------
It does not run through ``market_training.run_training``, so it writes no
experiment-ledger entry and consumes no budget. ``research.py`` sets that rule
explicitly: independent research belongs in an independent script. The walk is
the same one ``market_research_loop.py`` uses -- ``prepare_samples`` to build the
panel and ``split_before`` for the folds -- so the numbers are comparable to the
round-1 leaderboard rather than a reimplementation that might differ.

Reading the output
------------------
``top10_corr`` is the Pearson correlation between score and forward excess
return *inside the highest-scoring decile*. Negative means the model ranks its
own best ideas backwards. ``top50_excess`` is what holding the 50 highest-scored
names earned over the day's market mean. Both are computed per session and
averaged, exactly as in the earlier rounds.

A word on honesty across windows: the years are not independent draws. They
overlap in training data, and a market that trends one way for two years can
make one configuration look good or bad for reasons that will not repeat. The
point is not to estimate a Sharpe ratio but to ask a yes/no question -- does the
sign flip when the window moves? -- and the answer is informative either way.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from quant_stock.data import PROJECT_ROOT
from quant_stock.features import FEATURES
from quant_stock.market_training import (DEFAULT_SETTINGS, horizon_frame, prepare_samples,
                                         split_before)

ROOT = PROJECT_ROOT
OUT = ROOT / "outputs" / "market" / "regime_replay"

#: The production configuration, copied from ``model._new_model`` rather than
#: imported: ``model.py`` is fingerprinted and this script must not become a
#: reason to touch it.
BASE = {
    "objective": "regression", "n_estimators": 1000, "learning_rate": 0.03,
    "num_leaves": 15, "max_depth": 6, "min_child_samples": 100,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
    "reg_lambda": 1.0, "random_state": 42, "n_jobs": 4, "verbosity": -1,
    "deterministic": True, "force_col_wise": True,
}


def segment_correlations(frame: pd.DataFrame) -> dict:
    """Score/target correlation inside the top, middle and bottom deciles.

    Computed per session and averaged, with a t statistic over sessions. This is
    the same function the round-1 loop used, kept in step with it so the numbers
    are comparable.
    """
    stores = {"pearson": {"top": [], "mid": [], "bot": []},
              "spearman": {"top": [], "mid": [], "bot": []}}
    for _, day in frame.groupby("date", observed=True):
        day = day.dropna(subset=["score", "target"])
        if len(day) < 100:
            continue
        ordered = day.sort_values("score", ascending=False)
        cut = max(1, len(ordered) // 10)
        for name, chunk in (("top", ordered.iloc[:cut]),
                            ("mid", ordered.iloc[cut:-cut]),
                            ("bot", ordered.iloc[-cut:])):
            if len(chunk) < 10 or chunk["score"].nunique() < 2 or chunk["target"].nunique() < 2:
                continue
            for method, store in stores.items():
                value = chunk["score"].corr(chunk["target"], method=method)
                if pd.notna(value):
                    store[name].append(value)
    out = {}
    for method, store in stores.items():
        prefix = "" if method == "pearson" else "rank_"
        for name, values in store.items():
            series = pd.Series(values, dtype="float64")
            key = f"{prefix}{name}10"
            out[f"{key}_corr"] = float(series.mean()) if len(series) > 1 else float("nan")
            out[f"{key}_t"] = (float(series.mean() / (series.std(ddof=1) / np.sqrt(len(series))))
                               if len(series) > 1 and series.std(ddof=1) > 0 else float("nan"))
    return out


def portfolio_metrics(frame: pd.DataFrame, top_k: int = 50) -> dict:
    rows = []
    for _, day in frame.groupby("date", observed=True):
        day = day.dropna(subset=["target", "score"])
        if len(day) < top_k:
            continue
        rows.append(float(day.nlargest(top_k, "score")["target"].mean()))
    series = pd.Series(rows, dtype="float64")
    if len(series) < 2 or series.std(ddof=1) == 0:
        return {"top50_excess": float("nan"), "top50_t": float("nan"),
                "top50_positive": float("nan"), "top50_sessions": int(len(series))}
    stderr = series.std(ddof=1) / np.sqrt(len(series))
    return {"top50_excess": float(series.mean()),
            "top50_t": float(series.mean() / stderr),
            "top50_positive": float((series > 0).mean()),
            "top50_sessions": int(len(series))}


def bottom_metrics(frame: pd.DataFrame, top_k: int = 50) -> dict:
    """The lowest-scored basket.

    Round 3 found that in the 2026 window even the *bottom* 50 lost to the market,
    which is what turned "the model is inverted" into "nothing long-only worked".
    Computing it here checks whether that was peculiar to the window.
    """
    rows = []
    for _, day in frame.groupby("date", observed=True):
        day = day.dropna(subset=["target", "score"])
        if len(day) < top_k:
            continue
        rows.append(float(day.nsmallest(top_k, "score")["target"].mean()))
    series = pd.Series(rows, dtype="float64")
    if len(series) < 2 or series.std(ddof=1) == 0:
        return {"bot50_excess": float("nan"), "bot50_t": float("nan")}
    stderr = series.std(ddof=1) / np.sqrt(len(series))
    return {"bot50_excess": float(series.mean()), "bot50_t": float(series.mean() / stderr)}


def run_window(data: pd.DataFrame, dates: pd.DatetimeIndex, horizon: int,
               eval_start: pd.Timestamp, eval_end: pd.Timestamp, settings: dict,
               patience: int = 40) -> tuple[dict, pd.DataFrame]:
    """Train on everything before ``eval_start`` and score ``eval_start..eval_end``.

    One fold, not five. Each ``--through`` value asks "if I had stopped the clock
    here, what would the model have done on the following year?" -- a single
    out-of-sample block is exactly the right shape for that question, and using
    the same 750/252 train/validation split keeps it comparable to the round-1
    numbers.
    """
    frame = horizon_frame(data, horizon)
    evaluation = frame.loc[frame.date.between(eval_start, eval_end)
                           & (frame.label_end_date <= eval_end)].dropna(subset=["target"])
    if evaluation.empty:
        raise ValueError(f"{eval_start.date()}–{eval_end.date()} 区间没有可评估样本")
    boundary = evaluation.date.min()
    training, validation = split_before(frame, dates, boundary, settings)
    training = training.dropna(subset=[*FEATURES, "target"])
    validation = validation.dropna(subset=[*FEATURES, "target"])
    if training.empty or validation.empty:
        raise ValueError("训练或验证集为空")

    estimator = lgb.LGBMRegressor(**BASE)
    estimator.fit(training[FEATURES], training["target"],
                  eval_X=validation[FEATURES], eval_y=validation["target"],
                  callbacks=[lgb.early_stopping(patience, verbose=False)])
    trees = int(estimator.best_iteration_ or estimator.n_estimators)
    scored = evaluation.dropna(subset=FEATURES).copy()
    scored["score"] = estimator.predict(scored[FEATURES])

    record = {
        "eval_start": str(eval_start.date()), "eval_end": str(eval_end.date()),
        "train_sessions": int(training["date"].nunique()),
        "validation_sessions": int(validation["date"].nunique()),
        "eval_sessions": int(scored["date"].nunique()),
        "train_rows": int(len(training)), "trees": trees,
        "rank_ic": float(pd.Series(
            [g["score"].corr(g["target"], method="spearman")
             for _, g in scored.groupby("date", observed=True) if len(g) >= 100]).mean()),
    }
    record.update(segment_correlations(scored))
    record.update(portfolio_metrics(scored))
    record.update(bottom_metrics(scored))
    return record, scored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--through", default=None,
                        help="逗号分隔的评估终点（YYYY-MM-DD）；默认一组年度窗口")
    parser.add_argument("--report", default=str(OUT / "regime_replay.json"))
    args = parser.parse_args()

    settings = {**DEFAULT_SETTINGS}
    coverage = json.loads((ROOT / "outputs/market/coverage.json").read_text(encoding="utf-8"))
    latest = max(pd.Timestamp(row["end_date"]) for row in coverage["securities"] if row.get("end_date"))

    # Each entry is a one-year out-of-sample block ending at that date. They are
    # laid side by side rather than chained: the question is whether the sign
    # holds across *different* years, not whether one long backtest compounds.
    windows = ([(pd.Timestamp(value), ) for value in args.through.split(",")]
               if args.through else [
                   (pd.Timestamp("2022-12-30"),),
                   (pd.Timestamp("2023-12-29"),),
                   (pd.Timestamp("2024-12-31"),),
                   (pd.Timestamp("2025-12-31"),),
                   (latest,),
               ])

    records = []
    OUT.mkdir(parents=True, exist_ok=True)
    for (through,) in windows:
        started = time.time()
        # ``prepare_samples`` trims history to what the fold needs, so each
        # window is prepared on its own -- reusing one panel would hand the
        # later windows a shorter lookback than the earlier ones.
        data, dates, _ = prepare_samples(ROOT, coverage, settings, through)
        eval_end = through
        eval_start = (through.to_period("Q") - 3).start_time
        print(f"\n[window] 评估 {eval_start.date()} – {eval_end.date()}", flush=True)
        try:
            record, scored = run_window(data, dates, args.horizon, eval_start, eval_end, settings,
                                        args.patience)
        except Exception as error:
            record = {"eval_start": str(eval_start.date()), "eval_end": str(eval_end.date()),
                      "error": f"{type(error).__name__}: {error}"}
            print(f"  [fail] {record['error']}", flush=True)
            records.append(record)
            continue
        record["elapsed_s"] = round(time.time() - started, 1)
        record["deciles"] = decile_profile(scored)
        records.append(record)
        print(f"  top10 {record['top10_corr']:+.4f} (t={record['top10_t']:+.2f})  "
              f"top50 {record['top50_excess']:+.2%} (t={record['top50_t']:+.2f})  "
              f"bot50 {record['bot50_excess']:+.2%}  "
              f"trees={record['trees']}  {record['elapsed_s']}s", flush=True)

    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "regime_replay.csv", index=False, encoding="utf-8-sig")
    Path(args.report).write_text(json.dumps({
        "horizon": args.horizon, "config": BASE,
        "scope": ("跨年度回放：同一份生产配置，评估窗口平移到不同年份，"
                  "检验顶端反转是不是 2025-2026 那段窗口的特性。"
                  "不写实验账本、不消耗预算。"),
        "windows": records,
    }, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\n[report] {args.report}", flush=True)


def decile_profile(frame: pd.DataFrame) -> list[float]:
    buckets = []
    for _, day in frame.groupby("date", observed=True):
        day = day.dropna(subset=["score", "target"])
        if len(day) < 100:
            continue
        ordered = day.sort_values("score", ascending=False)
        cut = max(1, len(ordered) // 10)
        buckets.append([float(chunk["target"].mean()) for chunk in
                        (ordered.iloc[i * cut:(i + 1) * cut] for i in range(10))])
    if not buckets:
        return []
    return np.asarray(buckets, dtype="float64").mean(axis=0).round(6).tolist()


if __name__ == "__main__":
    main()
