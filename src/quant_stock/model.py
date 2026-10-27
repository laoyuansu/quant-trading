"""Models, purged chronological validation and signal analysis."""
from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import (FEATURES, build_dataset, build_features, build_labels,
                       market_calendar, resolve_feature_set)
from .execution import PortfolioResult, performance_metrics, simulate_portfolio


@dataclass
class FittedModel:
    estimator: object
    model_kind: str
    horizon: int
    feature_names: list[str]
    trained_until: str
    validation_until: str
    params: dict
    version: str
    best_iteration: int | None = None


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame
    folds: pd.DataFrame
    latest_model: FittedModel


@dataclass
class BacktestResult:
    predictions: pd.DataFrame
    daily_returns: pd.DataFrame
    metrics: dict
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    folds: pd.DataFrame = field(default_factory=pd.DataFrame)


def _new_model(params: dict | None = None) -> LGBMRegressor:
    settings = {
        "objective": "regression", "n_estimators": 500, "learning_rate": 0.03,
        "num_leaves": 15, "max_depth": 6, "min_child_samples": 100,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
        "reg_lambda": 1.0, "random_state": 42, "n_jobs": 4, "verbosity": -1,
        "deterministic": True, "force_col_wise": True,
    }
    settings.update(params or {})
    if settings["subsample"] < 1 and settings.get("subsample_freq", 0) <= 0:
        raise ValueError("行采样比例小于 1 时必须启用 subsample_freq。")
    if settings.get("max_depth", -1) > 0 and settings["num_leaves"] > 2 ** settings["max_depth"]:
        raise ValueError("num_leaves 不能超过 2^max_depth。")
    return LGBMRegressor(**settings)


def fit_model(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    model_kind: str = "lightgbm",
    params: dict | None = None,
    horizon: int = 5,
    feature_names: list[str] | None = None,
) -> FittedModel:
    """Fit preprocessing only on training data; validation controls early stop.

    ``feature_names`` defaults to the frozen phase-one fifteen. A caller that
    trains on a wider set must pass it here *and* through
    :func:`predict_scores`, because the fitted estimator's column layout is
    positional — feeding a differently-ordered frame scores noise.
    """
    params = dict(params or {})
    columns = list(FEATURES if feature_names is None else feature_names)
    kind = {"lgbm": "lightgbm", "linear": "ridge"}.get(model_kind, model_kind)
    if kind not in {"momentum", "ridge", "lightgbm"}:
        raise ValueError(f"未知模型：{model_kind}")
    training = train.dropna(subset=columns + ["target", "label_end_date"]).copy()
    validation = valid.dropna(subset=columns + ["target", "label_end_date"]).copy()
    if len(training) < 50 or validation.empty:
        raise ValueError("训练至少需要 50 条有效记录，验证段不能为空。")
    if pd.to_datetime(training["label_end_date"]).max() >= pd.to_datetime(validation["date"]).min():
        raise ValueError("训练标签跨越验证段：必须按 label_end_date 隔离。")
    if "horizon" in training and not training["horizon"].dropna().eq(horizon).all():
        raise ValueError("训练标签周期与模型周期不一致。")
    best = None
    if kind == "momentum":
        estimator = None
    elif kind == "ridge":
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=float(params.get("alpha", 100.0))))
        estimator.fit(training[columns], training["target"])
    else:
        settings = {key: value for key, value in params.items() if key != "early_stopping_rounds"}
        estimator = _new_model(settings)
        validation_args = ({"eval_X": validation[columns], "eval_y": validation["target"]}
                           if "eval_X" in inspect.signature(estimator.fit).parameters
                           else {"eval_set": [(validation[columns], validation["target"])]})
        estimator.fit(training[columns], training["target"], **validation_args,
                      callbacks=[early_stopping(int(params.get("early_stopping_rounds", 40)), verbose=False)])
        best = int(estimator.best_iteration_)
    trained_until = pd.Timestamp(training["label_end_date"].max()).strftime("%Y-%m-%d")
    validation_until = pd.Timestamp(validation["label_end_date"].max()).strftime("%Y-%m-%d")
    content = hashlib.sha256()
    for frame in (training, validation):
        content.update(pd.util.hash_pandas_object(frame[["date", "symbol", *columns, "target"]], index=False).to_numpy().tobytes())
    identity = json.dumps({"kind": kind, "horizon": horizon, "params": params, "features": columns, "train_end": trained_until, "valid_end": validation_until, "rows": len(training), "data_hash": content.hexdigest()}, sort_keys=True)
    return FittedModel(estimator, kind, horizon, columns, trained_until, validation_until, params, hashlib.sha256(identity.encode()).hexdigest()[:16], best)


def predict_scores(fitted: FittedModel, features: pd.DataFrame) -> pd.DataFrame:
    data = features.dropna(subset=fitted.feature_names).copy()
    if data.empty:
        return pd.DataFrame(columns=["date", "symbol", "score", "horizon", "model", "model_version"])
    if fitted.model_kind == "momentum":
        data["score"] = data["ret_20"] - data["ret_5"]
    else:
        data["score"] = fitted.estimator.predict(data[fitted.feature_names])
    data["horizon"] = fitted.horizon
    data["model"] = fitted.model_kind
    data["model_version"] = fitted.version
    return data.sort_values(["date", "score", "symbol"], ascending=[True, False, True]).reset_index(drop=True)


def walk_forward_predictions(
    panel: pd.DataFrame,
    horizon: int = 5,
    model_kind: str = "lightgbm",
    params: dict | None = None,
    evaluation_start: str = "20210101",
    train_sessions: int = 756,
    valid_sessions: int = 252,
    min_train_sessions: int = 252,
    features: pd.DataFrame | None = None,
    feature_set: str | list[str] | None = None,
) -> WalkForwardResult:
    _, columns = resolve_feature_set(feature_set)
    dataset = build_dataset(panel, horizon, features=features, feature_set=feature_set)
    calendar = market_calendar(panel)
    first = pd.Timestamp(evaluation_start)
    if first > calendar.max():
        raise ValueError("评估开始日期晚于行情结束日期。")
    periods = pd.period_range(first.to_period("Q"), calendar.max().to_period("Q"), freq="Q")
    predictions, fold_rows = [], []
    latest = None
    for number, period in enumerate(periods, start=1):
        eval_start = max(first, period.start_time)
        eval_end = min(period.end_time.normalize(), calendar.max())
        evaluation = dataset.loc[dataset["date"].between(eval_start, eval_end)].copy()
        if evaluation.empty:
            continue
        eval_start_actual = pd.Timestamp(evaluation["date"].min())
        prior_dates = calendar[calendar < eval_start_actual]
        if len(prior_dates) <= valid_sessions + min_train_sessions:
            continue
        valid_start = prior_dates[-valid_sessions]
        train_start_idx = max(0, len(prior_dates) - valid_sessions - train_sessions)
        train_start = prior_dates[train_start_idx]
        training = dataset.loc[
            (dataset["date"] >= train_start)
            & (dataset["date"] < valid_start)
            & (dataset["label_end_date"] < valid_start)
        ].dropna(subset=["target"])
        validation = dataset.loc[
            (dataset["date"] >= valid_start)
            & (dataset["date"] < eval_start_actual)
            & (dataset["label_end_date"] < eval_start_actual)
        ].dropna(subset=["target"])
        if training["date"].nunique() < min_train_sessions or validation.empty:
            continue
        latest = fit_model(training, validation, model_kind, params, horizon,
                           feature_names=columns)
        predicted = predict_scores(latest, evaluation)
        predicted["fold"] = number
        # Historical output needs scores and outcomes, not a second copy of all
        # raw quotes and features. Latest-day predict_scores still retains them.
        output_columns = ["date", "symbol", "score", "horizon", "model", "model_version", "next_return", "target", "label_start_date", "label_end_date", "fold"]
        predicted = predicted[[column for column in output_columns if column in predicted]]
        predictions.append(predicted)
        fold_rows.append({
            "fold": number, "model": latest.model_kind, "horizon": horizon,
            "train_start": training["date"].min(), "train_end": training["date"].max(),
            "valid_start": validation["date"].min(), "valid_end": validation["date"].max(),
            "eval_start": evaluation["date"].min(), "eval_end": evaluation["date"].max(),
            "train_label_max": training["label_end_date"].max(),
            "valid_label_max": validation["label_end_date"].max(),
            "train_rows": len(training), "valid_rows": len(validation), "eval_rows": len(evaluation),
            "model_version": latest.version, "best_iteration": latest.best_iteration,
        })
    if latest is None or not predictions:
        raise ValueError("没有足够历史数据构造滚动训练/验证/评估，请延后评估开始时间或扩大数据。")
    return WalkForwardResult(pd.concat(predictions, ignore_index=True), pd.DataFrame(fold_rows), latest)


def signal_diagnostics(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rows = predictions.dropna(subset=["score", "next_return"]).copy()
    ic_records = []
    quantile_records = []
    for date, group in rows.groupby("date", sort=True):
        n = len(group)
        rank_ic = group["score"].rank().corr(group["next_return"].rank()) if n >= 5 and group["score"].nunique() > 1 and group["next_return"].nunique() > 1 else np.nan
        ic_records.append({"date": date, "rank_ic": rank_ic, "n": n})
        if n >= 5 and group["score"].nunique() > 1:
            group = group.copy()
            group["quantile"] = pd.qcut(group["score"].rank(method="first"), 5, labels=False) + 1
            quantile_records.extend(group[["quantile", "next_return"]].to_dict("records"))
    ic = pd.DataFrame(ic_records, columns=["date", "rank_ic", "n"])
    if quantile_records:
        quantiles = pd.DataFrame(quantile_records).groupby("quantile")["next_return"].agg(mean_return="mean", count="size").reset_index()
    else:
        quantiles = pd.DataFrame(columns=["quantile", "mean_return", "count"])
    return {"daily_ic": ic, "quantile_returns": quantiles}


def run_backtest(
    panel: pd.DataFrame,
    train_end: str,
    top_fraction: float = 0.2,
    cost_bps: float = 10.0,
    horizon: int = 5,
    model_kind: str = "lightgbm",
    params: dict | None = None,
) -> BacktestResult:
    """Compatibility entry point now runs purged rolling evaluation after cutoff."""
    cutoff = pd.Timestamp(train_end)
    result = walk_forward_predictions(panel, horizon=horizon, model_kind=model_kind, params=params, evaluation_start=str((cutoff + pd.Timedelta(days=1)).date()))
    portfolio = simulate_portfolio(panel, result.predictions, top_fraction=top_fraction, cost_bps=cost_bps, rebalance_every=horizon)
    return BacktestResult(result.predictions, portfolio.daily_returns, portfolio.metrics, portfolio.trades, result.folds)

