"""Capacity probe: does the top-of-ranking sign reversal survive more trees?

Why this exists
---------------
``REPORT_SKIP_TOP.md`` ends with a diagnosis, not a fix. The fitted model has 29
trees and 15 leaves on 3.67M rows, ``ma_gap_20`` carries the largest gain, and
the cross-sectional correlation between score and ``ma_gap_20`` is -0.5996 in
all five quarters. The model is, in effect, an "oversold scorer". The top 10% of
its ranking inverts -- score rises, forward return falls (r = -0.0621, t = -5.14)
-- because ``ma_gap_20`` is non-monotone out there: the most oversold names have
both the highest rebound odds and the highest odds of falling further.

The proposal on the table was "raise ``num_leaves`` from 15 to 63/127, spend two
experiment units, see whether the reversal weakens". Two units out of three
remaining is a lot to pay for a question that can be asked more cheaply, so this
script asks it first, outside the ledger.

Why this costs no experiment budget
-----------------------------------
It does not call ``run_training`` and writes nothing under
``outputs/market/training``. ``research.py`` names this path explicitly when it
refuses an over-budget batch: "please confirm which existing results can be
given up, or **use a research script in an independent directory**". This is that
script. It is a diagnostic -- "is capacity the binding constraint?" -- not a new
production experiment, and its numbers are not a strategy claim.

What it does differently from ``run_training``
----------------------------------------------
The production path is 5 quarterly folds, each with its own train/validation
split and its own early-stopped model, plus a 6th on the mature tail for live
scoring. This script runs the same 5 folds and pools their predictions, so the
numbers are directly comparable to the report's 251-session figures.

A first version of this script fitted only the last fold (2026-10-08 --
2026-10-21). That was a mistake worth recording: the last quarter holds **10
sessions**, and its top-decile correlation (-0.3487) is roughly five times the
full-window figure (-0.0681). A sweep run on that fold alone would have
suggested the reversal was far larger than it is, and any apparent improvement
from capacity would have been measured against an outlier segment.

Configurations are nested so the comparison isolates capacity: same features,
same labels, same split, same seed. Only ``num_leaves`` / ``max_depth`` /
``n_estimators`` / early-stopping patience change. ``ma_gap_20`` is included in
the reported diagnostics because the diagnosis predicts it should weaken if
capacity is really the constraint.

Reading the output
------------------
The number that matters is ``top10_corr`` -- the within-top-decile correlation
between score and forward return. Baseline is -0.0621. If it climbs toward zero
or above as capacity grows, capacity is the constraint and the two budget units
are worth spending on a full walk-forward. If it stays negative across the whole
sweep, the feature set has no usable positive signal at the top in this window
and spending those units would buy the same answer more expensively.

``ma_gap_20_corr`` is the secondary read: if it decays with capacity, the model
stopped being a single-rule scorer, which is the mechanism the diagnosis names.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from quant_stock.data import PROJECT_ROOT
from quant_stock.market_training import DEFAULT_SETTINGS, horizon_frame, prepare_samples, split_before
from quant_stock.model import fit_model, predict_scores, signal_diagnostics

ROOT = PROJECT_ROOT
OUT = ROOT / "outputs" / "market" / "capacity_probe"

#: Nested sweep. The first entry is the production configuration, so the probe
#: reproduces the baseline it is comparing against rather than trusting the
#: number written in the report. Each step raises only capacity.
CONFIGS = [
    ("baseline_nl15", {"num_leaves": 15, "learning_rate": 0.03, "max_depth": 6, "n_estimators": 500}),
    ("nl63", {"num_leaves": 63, "learning_rate": 0.03, "max_depth": 6, "n_estimators": 1500}),
    ("nl127", {"num_leaves": 127, "learning_rate": 0.03, "max_depth": 8, "n_estimators": 3000}),
    ("nl255", {"num_leaves": 255, "learning_rate": 0.03, "max_depth": -1, "n_estimators": 4000}),
]

#: Extra params applied to every config. The production default is 40 rounds of
#: patience; a larger model needs more room to reach its own stopping point or
#: capacity is nominally raised without ever being used.
PATIENCE = 100


def segment_correlations(frame: pd.DataFrame, score: str = "score", target: str = "target") -> dict:
    """Within-segment cross-sectional correlation, the metric that exposed the bug.

    Computed per session then averaged, so a single session with a wide score
    spread cannot dominate. Both conventions are reported because the existing
    report used Pearson and the difference is not cosmetic: over the full window
    Pearson gives top/mid/bottom = -0.0621/+0.0175/+0.0386 while Spearman gives
    -0.0681/+0.0623/+0.0678. The top decile agrees in sign and rough size either
    way; the mid and bottom segments look three to four times stronger under
    Spearman, which is the rank-based quantity the portfolio actually acts on.

    Pearson is the reported number here so the output is directly comparable to
    ``REPORT_SKIP_TOP.md``; the Spearman block is the robustness check.
    """
    cuts = {"top": [], "mid": [], "bot": []}
    ranks = {"top": [], "mid": [], "bot": []}
    for _, day in frame.groupby("date", observed=True):
        day = day.dropna(subset=[score, target])
        if len(day) < 100:
            continue
        ordered = day.sort_values(score, ascending=False)
        cut = max(1, len(ordered) // 10)
        for name, chunk in (("top", ordered.iloc[:cut]),
                            ("mid", ordered.iloc[cut:-cut]),
                            ("bot", ordered.iloc[-cut:])):
            if len(chunk) < 10 or chunk[score].nunique() < 2 or chunk[target].nunique() < 2:
                continue
            for method, store in (("pearson", cuts), ("spearman", ranks)):
                value = chunk[score].corr(chunk[target], method=method)
                if pd.notna(value):
                    store[name].append(value)
    out = {}
    for prefix, store in (("", cuts), ("rank_", ranks)):
        for name, values in store.items():
            series = pd.Series(values, dtype="float64")
            key = f"{prefix}{name}10"
            if len(series) < 2:
                out[f"{key}_corr"] = float("nan")
                out[f"{key}_t"] = float("nan")
                out[f"{key}_sessions"] = int(len(series))
                continue
            mean = float(series.mean())
            stderr = float(series.std(ddof=1) / np.sqrt(len(series)))
            out[f"{key}_corr"] = mean
            out[f"{key}_t"] = float(mean / stderr) if stderr > 0 else float("nan")
            out[f"{key}_sessions"] = int(len(series))
    return out


def score_feature_corr(frame: pd.DataFrame, feature: str) -> dict:
    """Mean per-session cross-sectional correlation between score and a feature.

    Same reasoning as ``segment_correlations``: the report's -0.5996 for
    ``ma_gap_20`` is the per-session Pearson mean, so Pearson is returned as the
    comparable figure with Spearman beside it.
    """
    values = {"pearson": [], "spearman": []}
    for _, day in frame.groupby("date", observed=True):
        day = day.dropna(subset=["score", feature])
        if len(day) < 100 or day[feature].nunique() < 2:
            continue
        for method in values:
            value = day["score"].corr(day[feature], method=method)
            if pd.notna(value):
                values[method].append(value)
    return {method: (float(np.mean(series)) if series else float("nan"))
            for method, series in values.items()}


def evaluate(scored: pd.DataFrame, label: str) -> dict:
    # ``predict_scores`` returns its whole input frame with ``score`` attached,
    # so ``target`` / ``next_return`` / ``ma_gap_20`` come back with it. Merging
    # again would collide on ``target`` and produce suffixed columns.
    missing = {"target", "next_return", "ma_gap_20"} - set(scored.columns)
    if missing:
        raise KeyError(f"predict_scores 没有带回 {sorted(missing)}，无法计算分段相关")
    record = {"config": label, "rows": int(len(scored)), "sessions": int(scored["date"].nunique())}
    record.update(segment_correlations(scored))
    record["global_rank_ic"] = float(signal_diagnostics(scored)["daily_ic"].rank_ic.mean())
    record["ma_gap_20_corr"] = score_feature_corr(scored, "ma_gap_20")  # {"pearson":..,"spearman":..}

    # The portfolio-relevant quantity: what the top 50 actually earns, in excess
    # of the day's market mean (``target`` is already cross-sectionally demeaned,
    # so its mean over the top 50 is directly the excess return of that basket).
    top_rows = []
    for _, day in scored.groupby("date", observed=True):
        day = day.dropna(subset=["target"])
        if len(day) < 50:
            continue
        top_rows.append(float(day.nlargest(50, "score")["target"].mean()))
    if top_rows:
        top = pd.Series(top_rows, dtype="float64")
        record["top50_target_mean"] = float(top.mean())
        record["top50_target_t"] = float(top.mean() / (top.std(ddof=1) / np.sqrt(len(top)))) if top.std(ddof=1) > 0 else float("nan")
        record["top50_positive_share"] = float((top > 0).mean())

    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--configs", default=None,
                        help="comma-separated subset of config names (default: all)")
    parser.add_argument("--report", default=str(OUT / "capacity_probe.json"))
    args = parser.parse_args()

    wanted = set(args.configs.split(",")) if args.configs else None
    configs = [(name, params) for name, params in CONFIGS if wanted is None or name in wanted]

    # Keep the production horizons rather than narrowing to the one under study.
    # ``horizons`` is part of the per-security feature cache key and also decides
    # the warm-up window, so narrowing it would miss every cached partition and
    # rebuild 5,222 securities' features for no benefit -- the extra labels for
    # h10/h20 cost seconds, the feature rebuild costs minutes and would also
    # shift the data window the fold is measured on.
    settings = {**DEFAULT_SETTINGS}
    coverage = json.loads((ROOT / "outputs/market/coverage.json").read_text(encoding="utf-8"))
    available = [pd.Timestamp(row["end_date"]) for row in coverage.get("securities", []) if row.get("end_date")]
    through = max(available)
    print(f"[prepare] through={through.date()} horizons={settings['horizons']}", flush=True)
    data, dates, preparation = prepare_samples(ROOT, coverage, settings, through)
    print(f"[prepare] {preparation['feature_ready_securities']} securities, "
          f"{len(data):,} rows, eval_start={preparation['evaluation_start']}", flush=True)

    frame = horizon_frame(data, args.horizon)
    # Same quarterly walk-forward as production, so the pooled windows match.
    folds = []
    for period in pd.period_range(pd.Timestamp(preparation["evaluation_start"]).to_period("Q"),
                                  dates[-1].to_period("Q"), freq="Q"):
        evaluation = frame.loc[frame.date.between(period.start_time, period.end_time)
                               & (frame.label_end_date <= dates[-1])].dropna(subset=["target"])
        if evaluation.empty:
            continue
        boundary = evaluation.date.min()
        training, validation = split_before(frame, dates, boundary, settings)
        folds.append({"period": str(period), "boundary": boundary, "evaluation": evaluation,
                      "training": training, "validation": validation})
        print(f"[fold] {period} eval {boundary.date()} – {evaluation.date.max().date()} "
              f"({evaluation.date.nunique()} sessions); train {len(training):,} / "
              f"valid {len(validation):,} / eval {len(evaluation):,}", flush=True)
    if len(folds) < 4:
        raise SystemExit(f"只有 {len(folds)} 个季度段，不足以复现报告的窗口")

    records = []
    for name, params in configs:
        params = {**params, "early_stopping_rounds": PATIENCE}
        pieces, iterations = [], []
        for fold in folds:
            model = fit_model(fold["training"], fold["validation"], params=params, horizon=args.horizon)
            iterations.append(int(getattr(model, "best_iteration", -1)))
            pieces.append(predict_scores(model, fold["evaluation"]))
        # Pool every fold's out-of-sample scores into one frame: that is exactly
        # what production's ``evaluation_predictions.parquet`` holds, and the
        # report's 251-session figures are computed over it.
        scored = pd.concat(pieces, ignore_index=True)
        record = evaluate(scored, name)
        record["best_iterations"] = iterations
        records.append(record)
        print(f"[done] {name}: iters {iterations} "
              f"top10 {record['top10_corr']:+.4f} (t={record['top10_t']:+.2f}) "
              f"| rank top10 {record['rank_top10_corr']:+.4f} (t={record['rank_top10_t']:+.2f}) "
              f"mid {record['mid10_corr']:+.4f} bot {record['bot10_corr']:+.4f} "
              f"ic {record['global_rank_ic']:+.4f} "
              f"ma_gap20 {record['ma_gap_20_corr']['pearson']:+.4f} "
              f"top50 {record.get('top50_target_mean', float('nan')):+.4%}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    report = {"horizon": args.horizon, "patience": PATIENCE,
              "folds": [{"period": fold["period"], "eval_start": str(fold["boundary"].date()),
                         "eval_end": str(fold["evaluation"].date.max().date()),
                         "sessions": int(fold["evaluation"].date.nunique()),
                         "train_rows": len(fold["training"]), "valid_rows": len(fold["validation"]),
                         "eval_rows": len(fold["evaluation"])} for fold in folds],
              "scope": ("零预算诊断：不写实验账本，不做组合回测，不构成策略结论。"
                        "按生产同款 5 折 walk-forward 重新拟合，把各折样本外预测拼起来，"
                        "用于判断容量是否为顶端反转的约束。"),
              "baseline_reference": {"top10_corr": -0.0621, "top10_t": -5.14,
                                     "note": "REPORT_SKIP_TOP.md 记录的数字，口径为 251 个样本外交易日；"
                                             "本表 baseline_nl15 用同口径复算，两者应接近"},
              "configs": records}
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    pd.DataFrame(records).drop(columns=["top_features"], errors="ignore").to_csv(
        OUT / "capacity_probe.csv", index=False, encoding="utf-8-sig")
    print(f"[report] {args.report}")


if __name__ == "__main__":
    main()
