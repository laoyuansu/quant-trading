"""Test: does early stopping on validation rank IC fix the degenerate fold?

Findings so far
---------------
The production model early-stops on validation L2 with 40 rounds of patience.
Across the five walk-forward folds that yields ``best_iteration`` of
``[24, 113, 201, 1, 20]``. The 2026Q3 fold stops at tree 1: the fitted model is
a single 15-leaf tree, the 327,821 out-of-sample predictions take only 15
distinct values with std 0.00022 against a target std of 0.065. That fold is
26% of the evaluation window.

The cause is not a missing signal. The validation segment's own cross-sectional
rank IC is -0.0355 for ``ma_gap_20`` and -0.0273 for ``ret_20`` -- same sign as
every other fold, weaker but present. The cause is the metric: L2 on individual
forward returns is dominated by the target's own variance. R^2 at IC ~ 0.05 over
~5,000 names is about 0.25%, while the measured L2 improvement across 300 trees
is 0.000% to 0.245%. The validation loss is flat to within noise, so early
stopping fires on whichever round happened to sit lowest.

Why this script exists
----------------------
Raising ``num_leaves`` was the proposal on the table. The capacity sweep
(``scripts/market_capacity_probe.py``) showed it shrinks the top-decile reversal
from -0.063 to -0.033 but never removes it, and it does nothing for the
degenerate fold: nl63/nl127/nl255 all stop at tree 3 there instead of tree 1.
So capacity is not the binding constraint. This tests the metric instead.

Method
------
Same folds, same features, same labels, same split. The only change is the
early-stopping criterion: validation-set rank IC (averaged over sessions) with
``first_metric_only``, replacing L2. A second metric, L2, is recorded alongside
so the trade-off is visible rather than assumed.

The IC callback must align predictions with validation rows by position. The
validation frame is sorted by date and reset to a clean index before the groups
are cut, and the callback asserts the prediction length matches; an earlier
version skipped that and reported a perfect +1.0 IC on every fold, which is the
signature of comparing a series against itself.

What this does not settle
-------------------------
If IC early stopping picks a sane tree count everywhere, the next question is
whether the *top decile* improves -- global IC is the metric that hid the
reversal in the first place. This script reports both so the reader does not
have to trust the one that was already shown to be misleading.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from quant_stock.data import PROJECT_ROOT
from quant_stock.features import FEATURES
from quant_stock.market_training import DEFAULT_SETTINGS, horizon_frame, prepare_samples, split_before

ROOT = PROJECT_ROOT
OUT = ROOT / "outputs" / "market" / "capacity_probe"

BASE = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "max_depth": 6,
        "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": 42,
        "verbosity": -1, "deterministic": True, "force_col_wise": True}


def session_groups(valid: pd.DataFrame, minimum: int = 100) -> list[tuple[int, int]]:
    """Row offsets of each validation session, in the frame's own row order.

    Callers must pass a frame sorted by date with a clean RangeIndex; the
    callback indexes the raw prediction array with these offsets.
    """
    dates = valid["date"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1], True])
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if (b - a) >= minimum]


def rank_ic_metric(valid: pd.DataFrame, groups: list[tuple[int, int]]):
    """LightGBM eval callback returning mean within-session Spearman correlation.

    The call signature is ``(labels, preds)``, **not** ``(preds, labels)``.

    ``lightgbm.sklearn`` wraps a custom callable in
    ``_EvalFunctionWrapper.__call__``, which invokes ``self.func(labels, preds)``
    (see site-packages/lightgbm/sklearn.py:312). The plain-Booster API passes
    ``(preds, dataset)``, so a function written for one and handed to the other
    silently receives the labels where it expects predictions.

    That is exactly what happened on the first attempt here: the callback ranked
    the *labels* against the *labels* and returned +1.00000 on every fold, every
    round. A correlation of exactly 1.0 across five different folds is the
    signature of comparing a series to itself -- if this metric ever reads 1.0
    again, check the argument order before believing it.
    """
    targets = [valid["target"].to_numpy()[a:b] for a, b in groups]

    def metric(labels, preds):
        values = np.asarray(preds, dtype="float64").ravel()
        if len(values) != len(valid):
            raise ValueError(f"预测长度 {len(values)} 与验证集 {len(valid)} 不一致，索引会错位")
        # Guard against the argument-order bug recurring: predictions and labels
        # must not be the same array.
        if np.array_equal(values, np.asarray(labels, dtype="float64").ravel()):
            raise ValueError("收到的 labels 与 preds 完全相同，回调参数顺序有误")
        scores = []
        for (a, b), actual in zip(groups, targets):
            x = pd.Series(values[a:b]).rank().to_numpy()
            y = pd.Series(actual).rank().to_numpy()
            if x.std() > 0 and y.std() > 0:
                scores.append(float(np.corrcoef(x, y)[0, 1]))
        return "rank_ic", (float(np.mean(scores)) if scores else 0.0), True

    return metric


def segment_correlations(frame: pd.DataFrame) -> dict:
    """Top/mid/bottom decile within-segment correlation, Pearson and Spearman.

    Pearson is what ``REPORT_SKIP_TOP.md`` quotes; Spearman is the rank quantity
    a portfolio acts on. Both are reported because they disagree by 3-4x in the
    mid and bottom segments.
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
            if len(series) > 1 and series.std(ddof=1) > 0:
                out[f"{key}_t"] = float(series.mean() / (series.std(ddof=1) / np.sqrt(len(series))))
            else:
                out[f"{key}_t"] = float("nan")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--report", default=str(OUT / "ic_early_stopping.json"))
    args = parser.parse_args()

    settings = {**DEFAULT_SETTINGS}
    coverage = json.loads((ROOT / "outputs/market/coverage.json").read_text(encoding="utf-8"))
    through = max(pd.Timestamp(row["end_date"]) for row in coverage["securities"] if row.get("end_date"))
    data, dates, preparation = prepare_samples(ROOT, coverage, settings, through)
    frame = horizon_frame(data, args.horizon)

    out = {"horizon": args.horizon, "patience": args.patience,
           "scope": "零预算诊断：只测早停指标，不写实验账本，不构成策略结论。",
           "folds": [], "pooled": None}
    pieces = []
    for period in pd.period_range(pd.Timestamp(preparation["evaluation_start"]).to_period("Q"),
                                  dates[-1].to_period("Q"), freq="Q"):
        evaluation = frame.loc[frame.date.between(period.start_time, period.end_time)
                               & (frame.label_end_date <= dates[-1])].dropna(subset=["target"])
        if evaluation.empty:
            continue
        boundary = evaluation.date.min()
        training, validation = split_before(frame, dates, boundary, settings)
        training = training.dropna(subset=[*FEATURES, "target"])
        validation = validation.dropna(subset=[*FEATURES, "target"])
        validation = validation.sort_values("date", kind="stable").reset_index(drop=True)
        groups = session_groups(validation)
        history = {}
        model = lgb.LGBMRegressor(n_estimators=1000, **BASE)
        model.fit(training[FEATURES], training["target"],
                  eval_X=validation[FEATURES], eval_y=validation["target"],
                  eval_metric=[rank_ic_metric(validation, groups), "l2"],
                  callbacks=[lgb.record_evaluation(history),
                             lgb.early_stopping(args.patience, first_metric_only=True, verbose=False)])
        ic_curve = np.asarray(history["valid_0"]["rank_ic"], dtype="float64")
        l2_curve = np.asarray(history["valid_0"]["l2"], dtype="float64")
        record = {"period": str(period), "sessions": int(evaluation.date.nunique()),
                  "best_iteration": int(model.best_iteration_),
                  "ic_at_best": float(ic_curve[model.best_iteration_ - 1]),
                  "ic_round1": float(ic_curve[0]),
                  "ic_max": float(ic_curve.max()),
                  "ic_final": float(ic_curve[-1]),
                  "l2_round1": float(l2_curve[0]),
                  "l2_min": float(l2_curve.min()),
                  "target_variance": float(validation["target"].var()),
                  "trees_run": int(len(ic_curve))}
        out["folds"].append(record)
        print(f"[fold] {period} sessions={record['sessions']} best={record['best_iteration']} "
              f"IC@best={record['ic_at_best']:+.5f} IC_max={record['ic_max']:+.5f} "
              f"L2min/var={record['l2_min'] / record['target_variance']:.4f}", flush=True)
        scored = evaluation.dropna(subset=FEATURES).copy()
        scored["score"] = model.predict(scored[FEATURES])
        pieces.append(scored[["date", "symbol", "score", "target"]])

    scored = pd.concat(pieces, ignore_index=True)
    daily_ic = [g["score"].corr(g["target"], method="spearman")
                for _, g in scored.groupby("date", observed=True)
                if len(g) >= 100 and g["score"].nunique() > 1]
    out["pooled"] = {"rows": int(len(scored)), "sessions": int(scored["date"].nunique()),
                     "rank_ic": float(pd.Series(daily_ic, dtype="float64").mean())}
    out["pooled"].update(segment_correlations(scored))
    print(f"[pooled] IC={out['pooled']['rank_ic']:+.4f} "
          f"top10={out['pooled']['top10_corr']:+.4f} (t={out['pooled']['top10_t']:+.2f}) "
          f"rank_top10={out['pooled']['rank_top10_corr']:+.4f} "
          f"mid={out['pooled']['mid10_corr']:+.4f} bot={out['pooled']['bot10_corr']:+.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"[report] {args.report}")


if __name__ == "__main__":
    main()
