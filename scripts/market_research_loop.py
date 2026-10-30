"""Long-running research loop over the market-wide ranking model.

Why this exists
---------------
``REPORT_SKIP_TOP.md`` ends with a diagnosis and two candidate directions, each
costing experiment budget. Before spending the last three ledger units, the
cheap questions should be asked here: this script fits variants in an
independent directory, writes no experiment ledger entry (``research.py`` names
this path explicitly), and records every result so the next iteration starts
from what is known rather than from a hypothesis that was already killed.

How it self-updates
-------------------
State lives on disk, not in a conversation:

``outputs/market/research_loop/ledger.jsonl``
    One line per finished variant: parameters, per-fold tree counts, pooled
    metrics, and when it ran. Re-running skips anything already present, so an
    interrupted session resumes instead of repeating.

``outputs/market/research_loop/predictions/<variant>.parquet``
    Pooled out-of-sample scores per variant. Later analysis reads these instead
    of refitting, so a new diagnostic on old variants costs seconds.

``outputs/market/research_loop/LEADERBOARD.md``
    Regenerated from the ledger after every run. Sorted by the metric that
    actually matters (top-decile behaviour), not by global rank IC -- global IC
    is the number that hid the reversal in the first place.

Add a variant, re-run, and only the new one is fitted.

What a variant is
-----------------
Same five-fold walk-forward as production, same features, labels, split and
seed. A variant may change three things, and nothing else:

* ``params``       -- LightGBM hyperparameters (objective, capacity, regularisation)
* ``monotone``     -- per-feature monotone constraints on the score
* ``weight``       -- a function mapping a training frame to per-row weights

That is deliberately narrow. It isolates the model from the feature set and the
label, both of which earlier rounds already examined and cleared.

The metric that decides
-----------------------
``top10_corr``: the within-top-decile correlation between score and forward
return, per session, averaged. Negative means the model ranks its own best
ideas backwards, which is the defect this whole line of work is about.
``top50_excess``: what the 50 highest-scored names actually earned over the
day's market mean, which is what a long-only portfolio could have held.

Global rank IC is reported for continuity but never decides anything.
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
from quant_stock.market_training import DEFAULT_SETTINGS, horizon_frame, prepare_samples, split_before

ROOT = PROJECT_ROOT
OUT = ROOT / "outputs" / "market" / "research_loop"
LEDGER = OUT / "ledger.jsonl"
PREDICTIONS = OUT / "predictions"

BASE = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "max_depth": 6,
        "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": 42,
        "verbosity": -1, "deterministic": True, "force_col_wise": True,
        "n_estimators": 1000}


def tail_weights(frame: pd.DataFrame, strength: float = 4.0) -> np.ndarray:
    """Weight both tails of the cross-sectional return distribution more.

    A long-only top-k portfolio is hurt by two different errors: buying a name
    that falls (a false positive at the top of the ranking) and failing to buy a
    name that rises (a false negative). Squared error treats every name alike,
    so the ~5,000-name middle of the distribution, which the portfolio never
    touches, dominates the gradient. This reweights so the names that decide the
    outcome carry 1x-5x the influence of the median name.

    Ranks are computed within each date, so this is a cross-sectional statement
    and cannot leak the level of the market into the weights.
    """
    ranks = frame.groupby("date", observed=True)["target"].rank(pct=True)
    return (1.0 + strength * (ranks - 0.5).abs() * 2).to_numpy(dtype="float64")


VARIANTS: dict[str, dict] = {
    "baseline": {
        "description": "生产配置复现：L2 回归、15 叶、早停 40 轮",
        "params": {},
    },
    "huber": {
        "description": "Huber 损失：降低极端收益样本对梯度的支配",
        "params": {"objective": "huber", "alpha": 0.02},
    },
    "tail_weight": {
        "description": "按 |target| 横截面分位加权，两端最多 5 倍权重",
        "params": {},
        "weight": tail_weights,
    },
}

#: Retired after measurement, kept so nobody repeats them by mistake.
#:
#: ``mono_up`` / ``mono_down`` imposed a monotone constraint on ``ma_gap_20`` in
#: each direction. Both produced ``trees_per_fold`` of ``[24, 72, 75, 1, 15]``
#: and ``[24, 87, 125, 1, 15]`` while their scores correlated 0.9862 with each
#: other -- a sign that the constraint never bound. Direct inspection confirmed
#: it: forcing the direction the data disagrees with leaves LightGBM unable to
#: find any legal split, so it stops at zero trees and returns the initial
#: constant. The two variants measured "a constant" twice, not a direction.
#: A monotone experiment is only valid if ``trees_per_fold`` is comfortably
#: above zero; check that before reading any metric from it.
RETIRED = {
    "mono_up": {"description": "无效：单调约束导致 trees=0，见 RETIRED 注释"},
    "mono_down": {"description": "无效：单调约束导致 trees=0，见 RETIRED 注释"},
}


def read_ledger() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_ledger(record: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def segment_correlations(frame: pd.DataFrame) -> dict:
    """Top/mid/bottom decile correlation, Pearson and Spearman, per session.

    Pearson matches what ``REPORT_SKIP_TOP.md`` quotes; Spearman is the rank
    quantity the portfolio acts on. Both, because they disagree by 3-4x in the
    middle and bottom.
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
    """What the highest-scored names actually earned, versus the day's average.

    ``target`` is already cross-sectionally demeaned, so the mean over a basket
    is directly that basket's excess return. No costs, no lot sizes -- this is
    the signal's contribution before execution, which is the right thing to
    compare variants on.
    """
    rows = []
    for _, day in frame.groupby("date", observed=True):
        day = day.dropna(subset=["target", "score"])
        if len(day) < top_k:
            continue
        rows.append(float(day.nlargest(top_k, "score")["target"].mean()))
    series = pd.Series(rows, dtype="float64")
    if len(series) < 2:
        return {"top50_excess": float("nan"), "top50_t": float("nan"), "top50_positive": float("nan")}
    stderr = series.std(ddof=1) / np.sqrt(len(series))
    return {"top50_excess": float(series.mean()),
            "top50_t": float(series.mean() / stderr) if stderr > 0 else float("nan"),
            "top50_positive": float((series > 0).mean())}


def decile_profile(frame: pd.DataFrame) -> list[float]:
    """Mean forward excess return by score decile, D1 highest. Shape, not just sign."""
    buckets = []
    for _, day in frame.groupby("date", observed=True):
        day = day.dropna(subset=["target", "score"])
        if len(day) < 100:
            continue
        ordered = day.sort_values("score", ascending=False)
        cut = max(1, len(ordered) // 10)
        buckets.append([float(chunk["target"].mean()) for chunk in
                        (ordered.iloc[i * cut:(i + 1) * cut] for i in range(10))])
    if not buckets:
        return []
    return np.asarray(buckets, dtype="float64").mean(axis=0).round(6).tolist()


def build_estimator(variant: dict, feature_names: list[str]) -> lgb.LGBMRegressor:
    params = dict(BASE)
    params.update(variant.get("params", {}))
    if "monotone" in variant:
        params["monotone_constraints"] = [int(variant["monotone"].get(name, 0)) for name in feature_names]
        params["monotone_constraints_method"] = "advanced"
    return lgb.LGBMRegressor(**params)


def run_variant(name: str, variant: dict, folds: list[dict], horizon: int,
                patience: int = 40) -> dict:
    pieces, iterations = [], []
    started = time.time()
    for fold in folds:
        training = fold["training"].dropna(subset=[*FEATURES, "target"])
        validation = fold["validation"].dropna(subset=[*FEATURES, "target"])
        estimator = build_estimator(variant, list(FEATURES))
        fit_args = {}
        if variant.get("weight") is not None:
            fit_args["sample_weight"] = variant["weight"](training)
        estimator.fit(training[FEATURES], training["target"],
                      eval_X=validation[FEATURES], eval_y=validation["target"],
                      callbacks=[lgb.early_stopping(patience, verbose=False)], **fit_args)
        iterations.append(int(estimator.best_iteration_ or estimator.n_estimators))
        scored = fold["evaluation"].dropna(subset=FEATURES).copy()
        scored["score"] = estimator.predict(scored[FEATURES])
        pieces.append(scored[["date", "symbol", "score", "target"]])
        print(f"    [{name}] {fold['period']} trees={iterations[-1]}", flush=True)

    pooled = pd.concat(pieces, ignore_index=True)
    daily_ic = [g["score"].corr(g["target"], method="spearman")
                for _, g in pooled.groupby("date", observed=True)
                if len(g) >= 100 and g["score"].nunique() > 1]
    record = {"variant": name, "description": variant.get("description", ""),
              "params": variant.get("params", {}), "monotone": variant.get("monotone"),
              "weighted": variant.get("weight") is not None,
              "horizon": horizon, "patience": patience,
              "trees_per_fold": iterations, "rows": int(len(pooled)),
              "sessions": int(pooled["date"].nunique()),
              "rank_ic": float(pd.Series(daily_ic, dtype="float64").mean()),
              "deciles": decile_profile(pooled),
              "elapsed_s": round(time.time() - started, 1),
              "finished_at": pd.Timestamp.now().isoformat(timespec="seconds")}
    record.update(segment_correlations(pooled))
    record.update(portfolio_metrics(pooled))
    return record, pooled


def write_leaderboard(records: list[dict]) -> None:
    """Regenerate the ranking table from the ledger, newest state every time."""
    if not records:
        return
    frame = pd.DataFrame(records).drop_duplicates("variant", keep="last")
    frame = frame.sort_values("top10_corr", ascending=False)
    columns = ["variant", "top10_corr", "top10_t", "rank_top10_corr", "mid10_corr",
               "bot10_corr", "rank_ic", "top50_excess", "top50_t"]
    present = [c for c in columns if c in frame.columns]
    lines = ["# 研究循环排行榜", "",
             "按 `top10_corr`（顶端十分位内分数与未来收益的相关）从高到低排序。",
             "**这个值为负表示模型把自己的最佳想法排反了**，是本轮工作要修的东西。",
             "`rank_ic` 只作参照，不用于决策——全局 IC 正是当初掩盖反转的那个指标。", "",
             frame[present].to_markdown(index=False, floatfmt=".4f"), ""]
    if "deciles" in frame.columns:
        lines += ["## 十档形状（D1 分数最高）", "",
                  frame[["variant", "deciles"]].to_markdown(index=False), ""]
    (OUT / "LEADERBOARD.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--only", default=None, help="comma-separated variant names")
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--force", action="store_true", help="refit variants already in the ledger")
    args = parser.parse_args()

    wanted = set(args.only.split(",")) if args.only else None
    done = {row["variant"] for row in read_ledger()} if not args.force else set()
    pending = [(name, spec) for name, spec in VARIANTS.items()
               if (wanted is None or name in wanted) and name not in done]
    if not pending:
        print(f"[skip] 没有待跑变体（账本已有 {len(done)} 个）", flush=True)
        write_leaderboard(read_ledger())
        return

    settings = {**DEFAULT_SETTINGS}
    coverage = json.loads((ROOT / "outputs/market/coverage.json").read_text(encoding="utf-8"))
    through = max(pd.Timestamp(row["end_date"]) for row in coverage["securities"] if row.get("end_date"))
    data, dates, preparation = prepare_samples(ROOT, coverage, settings, through)
    frame = horizon_frame(data, args.horizon)

    folds = []
    for period in pd.period_range(pd.Timestamp(preparation["evaluation_start"]).to_period("Q"),
                                  dates[-1].to_period("Q"), freq="Q"):
        evaluation = frame.loc[frame.date.between(period.start_time, period.end_time)
                               & (frame.label_end_date <= dates[-1])].dropna(subset=["target"])
        if evaluation.empty:
            continue
        boundary = evaluation.date.min()
        training, validation = split_before(frame, dates, boundary, settings)
        folds.append({"period": str(period), "training": training,
                      "validation": validation, "evaluation": evaluation})
    print(f"[setup] {len(folds)} folds, {len(pending)} variant(s) pending, "
          f"{len(done)} already in ledger", flush=True)

    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    for name, spec in pending:
        print(f"[run] {name}: {spec.get('description', '')}", flush=True)
        try:
            record, pooled = run_variant(name, spec, folds, args.horizon, args.patience)
        except Exception as error:  # keep the loop alive so one bad variant cannot stall it
            append_ledger({"variant": name, "status": "failed", "error": f"{type(error).__name__}: {error}",
                           "finished_at": pd.Timestamp.now().isoformat(timespec="seconds")})
            print(f"[fail] {name}: {type(error).__name__}: {error}", flush=True)
            continue
        pooled.to_parquet(PREDICTIONS / f"{name}.parquet", index=False)
        append_ledger(record)
        print(f"[done] {name}: top10 {record['top10_corr']:+.4f} (t={record['top10_t']:+.2f}) "
              f"top50 {record['top50_excess']:+.4%} (t={record['top50_t']:+.2f}) "
              f"IC {record['rank_ic']:+.4f} [{record['elapsed_s']}s]", flush=True)

    write_leaderboard(read_ledger())
    print(f"[leaderboard] {OUT / 'LEADERBOARD.md'}", flush=True)


if __name__ == "__main__":
    main()
