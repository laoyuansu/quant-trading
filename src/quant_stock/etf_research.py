"""Time-series research for one fund, run beside the stock cross-section.

Why this cannot reuse the stock pipeline
----------------------------------------
``features.build_labels`` sets ``target = next_return - 当日横截面均值``. That
is right for a cross-section: a score then means "better than its peers". With
a single instrument the same-day mean *is* the observation, so every target
becomes exactly zero and no model can learn anything from it. This module
therefore builds absolute forward returns and never demeans. Everything else —
the purged split, the estimator, the simulator — is reused as-is.

What "parallel" means here
--------------------------
This track has its own ledger (``outputs/etf/experiment_ledger.jsonl``), its own
budget (``ETF_EXPERIMENT_LIMIT``) and its own artifacts under ``outputs/etf``.
It shares no cache key, no ledger row and no budget unit with the stock
experiments, and nothing here writes under ``outputs/research``. A run of this
module cannot invalidate or starve the 24-unit stock budget, and vice versa.

The honest limits, stated up front
----------------------------------
One instrument with about four years of history is a very small sample for a
learned model: 1,136 sessions against 15 features. The folds below are therefore
few, and the gate is stricter than the stock one on quarters and folds. A pass
here still would not be evidence of a durable edge — it would only be evidence
that the rule survived every quarter this sample contains.
"""
from __future__ import annotations

import hashlib
import json
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import PROJECT_ROOT, normalize_symbol
from .etf import ETF_RAW_DIR, KNOWN_FUNDS, load
from .execution import simulate_portfolio
from .features import build_features, market_calendar, resolve_feature_set
from .model import fit_model, predict_scores
from .research import frame_csv, now, read_json, write_json

OUTPUT = PROJECT_ROOT / "outputs" / "etf"
LEDGER = OUTPUT / "experiment_ledger.jsonl"

#: This track's own ceiling, **per instrument**. Kept separate from the stock
#: budget on purpose: a shared counter would let fund experiments consume units
#: reserved for the cross-section, which is the one budget rule the project has
#: held throughout.
#:
#: Per-instrument rather than track-wide because the honest unit of new
#: information here is a *different price series*, not a different model. Running
#: the same six fixed experiments on a second fund is a replication, not a search
#: — the models, horizons and thresholds are frozen before either run. Counting
#: it as new search would make the budget punish exactly the thing that most
#: needs doing, and would push a reader toward a single-fund conclusion drawn
#: from one time series. A track-wide cap also could not express the real risk,
#: which is tuning on many funds until one passes.
ETF_EXPERIMENT_LIMIT = 8

#: How many instruments the frozen plan may be replicated on. Fixed in advance:
#: a fund added after seeing results would be another search step, and the whole
#: point of the cap is that the reader can count the replications.
ETF_INSTRUMENT_LIMIT = 8

#: A fund trades without stamp duty and without a transfer fee, so its round
#: trip is materially cheaper than a stock's 10.2bp. 万2.5 commission plus a
#: margin, and the same 5bp slippage the stock track assumes — deliberately not
#: flattered, because an ETF's on-screen liquidity is not free at size.
ETF_COST_BPS = 3.0
ETF_SLIPPAGE_BPS = 5.0

#: Fixed before the first training run. Written into the frozen plan, never
#: adjusted afterwards: a threshold moved after seeing the result is not a test.
GATE = {
    "excess_total_return": ("扣费累计收益未超过买入持有", ">", 0.0),
    "rank_ic": ("分数与未来收益的时序相关未为正", ">", 0.0),
    "strategy_sharpe_no_risk_free": ("扣费夏普未为正", ">", 0.0),
    "strategy_max_drawdown_net": ("最大回撤超过预设研究筛选上限40%", ">=", -0.40),
    "stress_excess_total_return": ("提高成本后的累计收益未超过买入持有", ">", 0.0),
    "positive_quarters": ("不超过一半季度取得正超额收益", ">", 0.5),
    "fold_count": ("评估季度少于8个，样本不足以下结论", ">=", 8),
}


def build_ts_labels(panel: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Absolute t+1 open -> t+1+h open return, with no cross-sectional demeaning.

    Deliberately the same session-counted arithmetic as ``build_labels`` so the
    label means the same thing; only the final subtraction is dropped, and that
    difference is the entire point of this module.
    """
    if horizon < 1:
        raise ValueError("horizon 必须至少为 1 个交易日。")
    source = panel.copy()
    source["date"] = pd.to_datetime(source["date"])
    source["symbol"] = source["symbol"].astype(str).str.zfill(6)
    dates = market_calendar(source)
    source.attrs = {}
    pieces = []
    for symbol, rows in source.groupby("symbol", sort=False):
        frame = rows.drop_duplicates("date", keep="last").set_index("date").reindex(dates)
        opening = pd.to_numeric(frame["open"], errors="coerce").where(lambda x: x > 0)
        tradable = opening.notna()
        if "tradestatus" in frame:
            tradable &= pd.to_numeric(frame["tradestatus"], errors="coerce").fillna(0).eq(1)
        else:
            tradable &= pd.to_numeric(frame["volume"], errors="coerce").gt(0)
        start = pd.Series(dates, index=dates).shift(-1)
        end = pd.Series(dates, index=dates).shift(-(horizon + 1))
        value = opening.shift(-(horizon + 1)) / opening.shift(-1) - 1
        valid = tradable.shift(-1, fill_value=False) & tradable.shift(-(horizon + 1), fill_value=False)
        pieces.append(pd.DataFrame({
            "date": dates, "symbol": symbol, "next_return": value.where(valid).to_numpy(),
            "label_start_date": start.to_numpy(), "label_end_date": end.to_numpy(),
        }))
    labels = pd.concat(pieces, ignore_index=True)
    labels["target"] = labels["next_return"]
    labels["horizon"] = horizon
    return labels


def plan_experiments() -> list[dict]:
    """Three models over two horizons; six in total, under an eight-unit cap."""
    planned = []
    for horizon in (5, 10):
        for label, kind, params in (
            ("momentum", "momentum", {}),
            ("ridge", "ridge", {"alpha": 10.0}),
            ("lightgbm15", "lightgbm", {"num_leaves": 15, "learning_rate": .03}),
        ):
            planned.append({"experiment_id": f"etf_{label}_h{horizon}", "model_name": label,
                            "model_kind": kind, "horizon": horizon, "params": params,
                            "rebalance_every": horizon})
    return planned


def _ledger_rows() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(record: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def walk_forward_ts(panel: pd.DataFrame, horizon: int, model_kind: str, params: dict | None,
                    evaluation_start: str, train_sessions: int, valid_sessions: int,
                    features: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, object]:
    """Purged quarterly walk-forward on absolute returns.

    Same isolation rules as the stock path — a fold's training labels must end
    before its validation window opens, and validation labels before its
    evaluation window — because those rules are about time, not about how many
    instruments are in the panel.
    """
    labels = build_ts_labels(panel, horizon)
    dataset = features.merge(labels, on=["date", "symbol"], how="left", validate="one_to_one")
    calendar = market_calendar(panel)
    first = pd.Timestamp(evaluation_start)
    if first > calendar.max():
        raise ValueError("评估开始日期晚于行情结束日期。")
    periods = pd.period_range(first.to_period("Q"), calendar.max().to_period("Q"), freq="Q")
    predictions, fold_rows, latest = [], [], None
    for number, period in enumerate(periods, start=1):
        eval_start = max(first, period.start_time)
        eval_end = min(period.end_time.normalize(), calendar.max())
        evaluation = dataset.loc[dataset["date"].between(eval_start, eval_end)].copy()
        if evaluation.empty:
            continue
        eval_start_actual = pd.Timestamp(evaluation["date"].min())
        prior_dates = calendar[calendar < eval_start_actual]
        if len(prior_dates) <= valid_sessions + 126:
            continue
        valid_start = prior_dates[-valid_sessions]
        train_start_idx = max(0, len(prior_dates) - valid_sessions - train_sessions)
        train_start = prior_dates[train_start_idx]
        training = dataset.loc[
            (dataset["date"] >= train_start) & (dataset["date"] < valid_start)
            & (dataset["label_end_date"] < valid_start)
        ].dropna(subset=["target"])
        validation = dataset.loc[
            (dataset["date"] >= valid_start) & (dataset["date"] < eval_start_actual)
            & (dataset["label_end_date"] < eval_start_actual)
        ].dropna(subset=["target"])
        if training["date"].nunique() < 126 or validation.empty:
            continue
        latest = fit_model(training, validation, model_kind, params, horizon,
                           feature_names=feature_columns)
        predicted = predict_scores(latest, evaluation)
        predicted["fold"] = number
        predictions.append(predicted[[c for c in
                                      ("date", "symbol", "score", "horizon", "model", "model_version",
                                       "next_return", "target", "label_start_date", "label_end_date", "fold")
                                      if c in predicted]])
        fold_rows.append({"fold": number, "horizon": horizon, "model": latest.model_kind,
                          "train_start": training["date"].min(), "train_end": training["date"].max(),
                          "valid_start": validation["date"].min(), "valid_end": validation["date"].max(),
                          "eval_start": evaluation["date"].min(), "eval_end": evaluation["date"].max(),
                          "train_label_max": training["label_end_date"].max(),
                          "valid_label_max": validation["label_end_date"].max(),
                          "train_rows": len(training), "valid_rows": len(validation),
                          "eval_rows": len(evaluation), "best_iteration": latest.best_iteration})
    if latest is None or not predictions:
        raise ValueError("没有足够历史构造滚动训练/验证/评估；该基金样本过短。")
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(fold_rows), latest


def compounded_excess(quarters: pd.DataFrame) -> float | None:
    """What the account gained over the benchmark, as a ratio of growth factors.

    ``(1 + strategy) / (1 + benchmark) - 1`` over the whole period, computed from
    the quarterly legs. Two things this is *not*:

    * not the sum of quarterly differences — that flatters a volatile rule,
      which is why the project reports a compounded figure at all;
    * not the product of quarterly differences either. An earlier version
      compounded ``strategy_q - benchmark_q``, and that is not a return: a flat
      strategy in a quarter where the benchmark rose 29.7% reported -29.7% when
      the account had actually fallen behind by 22.9% of the benchmark's end
      value. Compounding a difference drifts from the ratio by roughly the
      benchmark's own growth, so the error is one-sided — it understates every
      positive and exaggerates every negative. On the stored artifacts it
      flipped the sign of 44 of 366.

    The ratio telescopes: the product of quarterly growth-factor ratios equals
    the ratio of the totals, so this equals ``excess_total_return_net`` in
    ``performance_metrics`` computed by a completely different route. A test
    pins that agreement, because two independent computations disagreeing is
    how this bug would have been caught earlier.
    """
    if quarters is None or quarters.empty:
        return None
    if not {"strategy", "benchmark"}.issubset(quarters.columns):
        return None
    growth = float((1 + quarters["strategy"]).prod() / (1 + quarters["benchmark"]).prod() - 1)
    return growth


def time_series_ic(predictions: pd.DataFrame) -> float:
    """Correlation between score and the return that followed it, over time.

    Not Rank IC: with one instrument per date there is no cross-section to rank
    within, and ``signal_diagnostics`` would return NaN for every row. This is
    the plain Spearman correlation across sessions, which asks a different and
    weaker question — "when the score was high, were the next few days better" —
    and must not be compared with the stock track's Rank IC.
    """
    data = predictions.dropna(subset=["score", "next_return"])
    if len(data) < 10 or data["score"].nunique() < 3:
        return float("nan")
    return float(data["score"].rank().corr(data["next_return"].rank()))


def _gate(row: dict, folds: pd.DataFrame) -> dict:
    def value(name):
        try:
            number = float(row.get(name))
            return number if np.isfinite(number) else float("-inf")
        except (TypeError, ValueError):
            return float("-inf")
    checks = {}
    for key, (reason, operator, threshold) in GATE.items():
        actual = value(key)
        checks[reason] = bool(actual > threshold) if operator == ">" else bool(actual >= threshold)
    failed = [reason for reason, passed in checks.items() if not passed]
    return {"status": "failed" if failed else "passed",
            "reasons": failed or ["通过预设历史研究筛选；单标的样本有限，仍需前瞻验证"],
            "criteria": checks,
            "note": "40%回撤是本轨道的筛选值，不是风险预算；单标的时序模型不能与股票横截面的 Rank IC 直接比较。"}


def run(symbol: str, output_dir: Path = OUTPUT, evaluation_start: str = "20230101",
        train_sessions: int = 252, valid_sessions: int = 63,
        enforce_track_limits: bool = True) -> dict:
    """Train the planned fund experiments and gate the winner.

    ``enforce_track_limits`` exists because two different questions get run
    through this function. The six-fund track asks "does this rule work on a few
    names" and needs a cap that stops it growing quietly. The pool study asks
    "does the rule work across a wide cross-section" and needs its own budget,
    fixed in ``reports/ETF_POOL_STOP_CRITERIA.md`` before it ran — a cap of eight
    instruments there would prevent the experiment from being run at all.

    The pool study therefore runs with ``enforce_track_limits=False`` and is
    bounded by its own pre-registered rule instead. This is not a relaxation of
    the six-fund cap: that track's ledger and limits are untouched, and the two
    write to different directories.
    """
    code = normalize_symbol(symbol)
    frame = load(code, ETF_RAW_DIR)
    panel = frame.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    calendar = market_calendar(panel)
    panel.attrs["market_calendar"] = calendar
    panel.attrs["universe_identity"] = {"type": "single_fund", "symbol": code,
                                        "name": KNOWN_FUNDS.get(code)}
    output_dir = Path(output_dir) / code
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_set_name, feature_columns = resolve_feature_set("base")
    features = build_features(panel, feature_set=feature_set_name)
    fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(panel[["date", "close", "volume"]], index=False).values.tobytes()
    ).hexdigest()[:16]
    dataset_id = hashlib.sha256(
        (fingerprint + "".join(feature_columns)).encode()).hexdigest()[:16]
    settings = {"symbol": code, "evaluation_start": evaluation_start,
                "train_sessions": train_sessions, "valid_sessions": valid_sessions,
                "dataset": dataset_id, "feature_names": feature_columns,
                "feature_set": feature_set_name,
                "costs": {"cost_bps": ETF_COST_BPS, "slippage_bps": ETF_SLIPPAGE_BPS}}
    planned = plan_experiments()
    write_json(output_dir / "plan.json", {"frozen_at": now(), "max_experiments": ETF_EXPERIMENT_LIMIT,
                                          "settings": settings, "experiments": planned, "gate": GATE})
    ledger = _ledger_rows()
    # The cap counts this instrument's own started keys, not the whole track's:
    # replicating a frozen plan on another fund is a replication, not a search.
    started = {r.get("key") for r in ledger
               if r.get("event") == "started" and (r.get("settings") or {}).get("symbol") == code}
    instruments = {str((r.get("settings") or {}).get("symbol")) for r in ledger
                   if r.get("event") == "started" and (r.get("settings") or {}).get("symbol")}
    if enforce_track_limits and code not in instruments and len(instruments) >= ETF_INSTRUMENT_LIMIT:
        raise RuntimeError(f"ETF 轨道已达 {ETF_INSTRUMENT_LIMIT} 个标的的上限，拒绝新增。")
    results = []
    for spec in planned:
        key = hashlib.sha256(json.dumps({**spec, **settings}, sort_keys=True, default=str).encode()).hexdigest()[:16]
        artifact = output_dir / "experiments" / spec["experiment_id"] / key
        result_path = artifact / "result.json"
        if result_path.exists():
            print(f"[cache] {spec['experiment_id']}", flush=True)
            results.append(read_json(result_path))
            continue
        if enforce_track_limits and key not in started and len(started) >= ETF_EXPERIMENT_LIMIT:
            raise RuntimeError(f"{code} 的实验预算 {ETF_EXPERIMENT_LIMIT} 已用尽，拒绝开始新训练。")
        if key not in started:
            _append({"event": "started", "key": key, "spec": spec, "settings": settings, "at": now()})
            started.add(key)
        artifact.mkdir(parents=True, exist_ok=True)
        print(f"[train] {spec['experiment_id']}", flush=True)
        try:
            predictions, folds, _ = walk_forward_ts(
                panel, spec["horizon"], spec["model_kind"], spec["params"],
                evaluation_start, train_sessions, valid_sessions, features, feature_columns)
            portfolio = simulate_portfolio(
                panel, predictions, top_k=1, top_fraction=1.0, max_weight=1.0,
                rebalance_every=spec["rebalance_every"], cost_bps=ETF_COST_BPS,
                slippage_bps=ETF_SLIPPAGE_BPS, initial_cash=1_000_000.0)
            stress = simulate_portfolio(
                panel, predictions, top_k=1, top_fraction=1.0, max_weight=1.0,
                rebalance_every=spec["rebalance_every"], cost_bps=ETF_COST_BPS * 2,
                slippage_bps=ETF_SLIPPAGE_BPS * 2, initial_cash=1_000_000.0)
            daily = portfolio.daily_returns.copy()
            quarter_rows = []
            for _, fold in folds.iterrows():
                segment = daily.loc[daily["date"].between(pd.Timestamp(fold["eval_start"]),
                                                          pd.Timestamp(fold["eval_end"]))]
                if segment.empty:
                    continue
                net = pd.to_numeric(segment["net_return"], errors="coerce").fillna(0)
                bench = pd.to_numeric(segment["benchmark_net_return"], errors="coerce").fillna(0)
                quarter_rows.append({"fold": int(fold["fold"]),
                                     "eval_start": fold["eval_start"], "eval_end": fold["eval_end"],
                                     "strategy": float((1 + net).prod() - 1),
                                     "benchmark": float((1 + bench).prod() - 1)})
            quarters = pd.DataFrame(quarter_rows)
            if not quarters.empty:
                quarters["excess"] = quarters["strategy"] - quarters["benchmark"]
            row = {**spec, "status": "completed", "key": key, "dataset": dataset_id,
                   "fold_count": int(len(folds)), "rank_ic": time_series_ic(predictions),
                   "artifact_dir": str(artifact), "completed_at": now().isoformat()}
            row.update(portfolio.metrics)
            row["excess_total_return"] = (float(row.get("strategy_total_return_net", 0))
                                          - float(row.get("benchmark_total_return_net", 0)))
            row["stress_excess_total_return"] = (float(stress.metrics.get("strategy_total_return_net", 0))
                                                 - float(stress.metrics.get("benchmark_total_return_net", 0)))
            row["positive_quarters"] = float((quarters["excess"] > 0).mean()) if len(quarters) else 0.0
            row["quarter_count"] = int(len(quarters))
            # Compounded excess is the ratio of the two growth factors, not the
            # product of quarterly *differences*. See ``compounded_excess``.
            row["compounded_excess"] = compounded_excess(quarters)
            row["worst_quarter_excess"] = float(quarters["excess"].min()) if len(quarters) else None
            row["selection_score"] = row["excess_total_return"]
            row["gate"] = _gate(row, folds)
            frame_csv(predictions, artifact / "predictions.csv")
            frame_csv(portfolio.daily_returns, artifact / "daily_returns.csv")
            frame_csv(portfolio.trades, artifact / "trades.csv")
            frame_csv(folds, artifact / "fold_metrics.csv")
            frame_csv(quarters, artifact / "quarters.csv")
            write_json(result_path, row)
            _append({"event": "completed", "key": key, "at": now(), "artifact": str(artifact)})
        except Exception as exc:
            row = {**spec, "status": "failed", "key": key, "error": str(exc)}
            write_json(artifact / "failure.json", {**row, "traceback": traceback.format_exc()})
            _append({"event": "failed", "key": key, "error": str(exc), "at": now()})
            print(f"[failed] {spec['experiment_id']}: {exc}", flush=True)
        results.append(row)
    completed = [row for row in results if row.get("status") == "completed"]
    if not completed:
        raise RuntimeError("ETF 轨道没有实验成功，详见 experiments/*/failure.json")
    best = max(completed, key=lambda row: row.get("selection_score", -np.inf))
    summary = {"generated_at": now(), "symbol": code, "name": KNOWN_FUNDS.get(code),
               "selected_experiment": best["experiment_id"], "dataset": dataset_id,
               "completed_experiments": len(completed), "failed_experiments": len(results) - len(completed),
               "experiment_budget": ETF_EXPERIMENT_LIMIT, "gate": best["gate"], "metrics": best,
               "comparison_period": "已用于模型选择的历史滚动评估，非最终未见测试",
               "note": "单标的时序轨道；不与股票横截面的 Rank IC 或超额收益直接比较。"}
    write_json(output_dir / "summary.json", summary)
    frame_csv(pd.DataFrame([{k: v for k, v in row.items() if k not in {"params", "gate"}}
                            for row in results]), output_dir / "experiments.csv")
    return summary


def latest_signal(symbol: str, output_dir: Path = OUTPUT) -> dict:
    """Score the newest session with the selected experiment, for the daily run."""
    code = normalize_symbol(symbol)
    target = Path(output_dir) / code
    summary = read_json(target / "summary.json", {})
    if not summary:
        raise FileNotFoundError(f"先运行 ETF 研究，{code} 还没有 summary.json。")
    frozen = read_json(target / "plan.json", {}).get("settings", {})
    feature_columns = list(frozen.get("feature_names") or [])
    frame = load(code, ETF_RAW_DIR)
    panel = frame.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel.attrs["market_calendar"] = market_calendar(panel)
    features = build_features(panel, feature_set=feature_columns)
    signal_date = pd.Timestamp(panel["date"].max())
    latest = features.loc[features.date == signal_date].dropna(subset=feature_columns)
    if latest.empty:
        raise ValueError("最新交易日没有足够有效特征。")
    best = summary["metrics"]
    dataset = build_ts_labels(panel, best["horizon"]).pipe(
        lambda labels: features.merge(labels, on=["date", "symbol"], how="left", validate="one_to_one"))
    mature = dataset.loc[pd.to_datetime(dataset["label_end_date"]) <= signal_date]
    dates = pd.DatetimeIndex(mature["date"].unique()).sort_values()
    valid_n = min(int(frozen.get("valid_sessions", 63)), max(20, len(dates) // 5))
    valid_start = dates[-valid_n]
    train = mature.loc[(mature["date"] < valid_start) & (pd.to_datetime(mature["label_end_date"]) < valid_start)]
    train_dates = pd.DatetimeIndex(train["date"].unique()).sort_values()
    train_n = int(frozen.get("train_sessions", 252))
    if len(train_dates) > train_n:
        train = train.loc[train["date"] >= train_dates[-train_n]]
    valid = mature.loc[mature["date"] >= valid_start]
    fitted = fit_model(train, valid, best["model_kind"], best.get("params"), best["horizon"],
                       feature_names=feature_columns)
    scores = predict_scores(fitted, latest)
    record = {"symbol": code, "name": KNOWN_FUNDS.get(code), "signal_date": str(signal_date.date()),
              "score": float(scores["score"].iloc[0]), "horizon": best["horizon"],
              "model": best["model_name"], "experiment": best["experiment_id"],
              "gate": summary["gate"]["status"],
              "stance": "持有" if float(scores["score"].iloc[0]) > 0 else "空仓",
              "note": "单标的时序模型的方向判断，无横截面排序含义，不是买入建议。"}
    write_json(target / "latest_signal.json", record)
    return record
