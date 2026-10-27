from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .data import PROJECT_ROOT, data_quality_summary, load_panel
from .model import (
    FEATURES, build_dataset, build_features, fit_model, predict_scores,
    signal_diagnostics, simulate_portfolio, walk_forward_predictions,
)
from .features import resolve_feature_set

SHANGHAI = timezone(timedelta(hours=8))
OUTPUT = PROJECT_ROOT / "outputs" / "research"
EXPERIMENT_LIMIT = 24


def now() -> datetime:
    return datetime.now(SHANGHAI)


def _json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Normalize non-finite values to null rather than producing invalid JSON.
    def clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        if isinstance(obj, (float, np.floating)) and not math.isfinite(float(obj)):
            return None
        return obj
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2,
                                    default=_json_default, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def frame_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def _fingerprint(panel: pd.DataFrame) -> str:
    columns = sorted(set(panel.columns) & {"symbol", "date", "open", "high", "low", "close", "volume", "amount", "turnover", "raw_open", "raw_high", "raw_low", "raw_close", "raw_preclose", "tradestatus", "is_st"})
    digest = hashlib.sha256(pd.util.hash_pandas_object(panel[columns], index=False).values.tobytes())
    calendar = panel.attrs.get("market_calendar")
    if calendar is not None:
        digest.update(pd.DatetimeIndex(calendar).asi8.tobytes())
    digest.update(json.dumps(panel.attrs.get("universe_identity", {}), sort_keys=True, default=str).encode())
    for name in ("model.py", "features.py", "execution.py", "research.py", "conditions.py"):
        path = Path(__file__).with_name(name)
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def get_universe(config: dict) -> tuple[list[str], dict]:
    universe = read_json(PROJECT_ROOT / "data" / "universe.json", {})
    selected = universe.get("selected_symbols") or universe.get("symbols")
    use_cohort = config.get("research", {}).get("universe", "historical_cohort") == "historical_cohort"
    if use_cohort and isinstance(selected, list) and selected and isinstance(selected[0], str):
        return [str(s).split(".")[-1].zfill(6) for s in selected], universe
    return [str(s).zfill(6) for s in config.get("symbols", [])], {}


def research_panel(config: dict) -> tuple[pd.DataFrame, dict]:
    symbols, universe = get_universe(config)
    end = str(config.get("end_date", "today"))
    if end.lower() == "today":
        end = now().strftime("%Y%m%d")
    clock = now()
    completed_by = pd.Timestamp(clock.date()) - (pd.Timedelta(days=1) if clock.hour < 16 else pd.Timedelta(0))
    end = min(pd.Timestamp(end), completed_by).strftime("%Y%m%d")
    panel = load_panel(symbols=symbols or None, start_date=config.get("start_date"), end_date=end)
    calendar = calendar_dates()
    if len(calendar):
        panel.attrs["market_calendar"] = calendar[(calendar >= panel.date.min()) & (calendar <= panel.date.max())]
    panel.attrs["universe_identity"] = {key: universe.get(key) for key in ("type", "as_of", "selected_symbols", "selection_method", "historical_snapshot_verified")}
    return panel, universe


def calendar_dates() -> pd.DatetimeIndex:
    path = PROJECT_ROOT / "data" / "calendar.csv"
    if not path.exists():
        return pd.DatetimeIndex([])
    frame = pd.read_csv(path)
    date_col = "date" if "date" in frame else "calendar_date"
    flag_col = "is_trading_day" if "is_trading_day" in frame else "is_trading_day"
    if date_col not in frame or flag_col not in frame:
        return pd.DatetimeIndex([])
    mask = frame[flag_col].astype(str).str.lower().isin(["1", "1.0", "true"])
    return pd.DatetimeIndex(pd.to_datetime(frame.loc[mask, date_col], errors="coerce").dropna()).sort_values().unique()


def next_execution_date(signal_date: pd.Timestamp, offset: int = 1) -> pd.Timestamp | None:
    calendar = calendar_dates()
    future = calendar[calendar > pd.Timestamp(signal_date).normalize()]
    return pd.Timestamp(future[offset - 1]) if len(future) >= offset else None


def data_quality(panel: pd.DataFrame, universe: dict | None = None) -> dict:
    universe = universe or {}
    issues: list[str] = []
    limitations = [str(x) for x in universe.get("limitations", [])]
    required = ["raw_open", "raw_close", "raw_preclose", "tradestatus", "is_st"]
    missing = [col for col in required if col not in panel]
    if missing:
        issues.append("缺少实际成交价或交易状态字段：" + ", ".join(missing))
    latest = pd.Timestamp(panel["date"].max())
    at_latest = panel.loc[panel["date"] == latest]
    execution_complete = not missing
    if execution_complete:
        execution_complete = bool(at_latest[required].notna().all().all())
        if not execution_complete:
            issues.append("最新日部分证券缺少实际成交价或交易状态")
    if not universe:
        issues.append("尚无可追踪的历史股票池定义，当前为演示配置")
    elif not universe.get("historical_snapshot_verified", False):
        issues.append("历史成员快照尚未核实")
    missing_symbols = sorted(set(universe.get("selected_symbols", [])) - set(panel.symbol.unique()))
    if missing_symbols:
        issues.append("缺少已选择证券的行情：" + ", ".join(missing_symbols))
    if panel["symbol"].nunique() < 30:
        issues.append("研究股票池少于30只，分组和组合评估不足")
    calendar = calendar_dates()
    clock = now()
    completed_by = pd.Timestamp(clock.date())
    if clock.hour < 16:
        completed_by -= pd.Timedelta(days=1)
    known = calendar[calendar <= completed_by]
    calendar_current = len(calendar) > 0 and calendar.max() >= pd.Timestamp(clock.date())
    age_sessions = int(((known > latest) & (known <= completed_by)).sum()) if calendar_current else None
    # A provider can publish the newest session late (BaoStock often lags a
    # session on the evening of a trading day). Split the two consequences:
    # research evaluation is unaffected by one missing session at the edge,
    # because every label is historical and the whole panel shares the same
    # cut-off; a live candidate signal is NOT unaffected, because it would be
    # presented as executable while one session behind.
    publication_lag = age_sessions if age_sessions is not None else 0
    lag_beyond_publication = publication_lag > 1
    if not calendar_current:
        issues.append("交易日历不足，无法确认行情是否更新到最新已完成交易日")
    elif lag_beyond_publication:
        issues.append(f"行情落后 {publication_lag} 个已完成交易日，超过数据源正常发布延迟")
    if publication_lag > 0:
        limitations.append(f"行情落后最新已完成交易日 {publication_lag} 个，最新候选不视为可执行信号")
    if next_execution_date(latest) is None:
        issues.append("缺少下一交易日的已确认日历，执行日保持未知")
    if latest > pd.Timestamp(clock.date()):
        issues.append("行情包含晚于当前日期的数据")
    audit = data_quality_summary(PROJECT_ROOT / "data")
    audit_coverage = audit.get("coverage", {})
    if audit_coverage.get("hash_mismatches"):
        issues.append("数据清单与实际文件哈希不一致：" + ", ".join(audit_coverage["hash_mismatches"]))
    if audit_coverage.get("raw_price_missing_rows", 0) or audit_coverage.get("status_missing_rows", 0):
        issues.append("历史行情存在实际报价或交易状态缺口，详见数据清单")
    entries = audit.get("manifest", {}).get("files", {})
    used_symbols = set(panel.symbol.unique())
    invalid_ohlc = sum(int(entry.get("invalid_ohlc_rows", 0)) for symbol, entry in entries.items() if symbol in used_symbols)
    if invalid_ohlc:
        issues.append(f"历史行情存在 {invalid_ohlc} 条不合法OHLC记录")
    if not entries:
        issues.append("缺少带文件哈希的下载清单")
    for key in ("failures", "missing_symbols", "failed_symbols"):
        value = universe.get(key)
        if value:
            issues.append(f"股票池存在 {key}，详见数据清单")
    coverage = (panel.groupby("symbol").agg(start_date=("date", "min"), end_date=("date", "max"), rows=("date", "size"))
                .reset_index().to_dict("records"))
    limitations.extend([
        "历史固定队列与全市场/动态指数不同；结论仅覆盖该队列，不外推为全A股有效。",
        "日线不能还原盘口排队和成交量冲击，公司行动按复权价格与实际报价作近似处理。",
        "历史评估已用于研究选择，不是从未查看过的最终测试；需要后续前瞻样本。",
    ])
    return {"status": "ready" if not issues else "insufficient_data", "issues": issues,
            "limitations": list(dict.fromkeys(limitations)), "coverage": coverage,
            "latest_date": latest, "symbols": int(panel.symbol.nunique()), "rows": len(panel),
            "execution_data_complete": execution_complete, "calendar_current": calendar_current,
            "data_age_sessions": age_sessions,
            # Live-signal staleness stays strict: any missing session at the edge
            # means a fresh candidate cannot be called executable today.
            "is_stale": bool(age_sessions is not None and age_sessions > 0),
            "research_stale": bool(lag_beyond_publication),
            "universe": universe, "manifest_audit": audit_coverage}


def experiment_plan() -> list[dict]:
    result = []
    for horizon in (5, 10, 20):
        for label, kind, params in (
            ("momentum", "momentum", {}), ("ridge", "ridge", {"alpha": 10.0}),
            ("lightgbm15", "lightgbm", {"num_leaves": 15, "learning_rate": .03}),
            ("lightgbm31", "lightgbm", {"num_leaves": 31, "learning_rate": .05}),
        ):
            result.append({"experiment_id": f"{label}_h{horizon}", "model_name": label,
                           "model_kind": kind, "horizon": horizon, "params": params,
                           "rebalance_every": horizon})
    return result


def _experiment_key(spec: dict, settings: dict) -> str:
    """Cache key for one experiment: its own spec plus the run-wide settings."""
    return hashlib.sha256(json.dumps({**spec, **settings}, sort_keys=True,
                                     default=_json_default).encode()).hexdigest()[:16]


def _uncached(planned: list[dict], settings: dict, output_dir: Path,
              started_keys: set[str]) -> list[str]:
    """Experiments this run would have to train from scratch.

    Cached results and already-started attempts cost nothing, so only the
    remainder can consume budget. Counting them up front is what lets the run
    refuse before it touches anything.
    """
    pending = []
    for spec in planned:
        key = _experiment_key(spec, settings)
        cached = (output_dir / "experiments" / spec["experiment_id"] / key / "result.json").exists()
        if not cached and key not in started_keys:
            pending.append(spec["experiment_id"])
    return pending


def _ledger_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_ledger(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=_json_default, allow_nan=False) + "\n")


def research_gate(row: dict, quality: dict, folds: pd.DataFrame) -> dict:
    def finite(name: str, fallback: float = -1.0) -> float:
        try:
            value = float(row.get(name))
            return value if math.isfinite(value) else fallback
        except (ValueError, TypeError):
            return fallback
    reasons = list(quality.get("issues", []))
    if len(folds) < 4:
        reasons.append("少于4个历史季度评估区间")
    if not bool(row.get("execution_data_complete", False)):
        reasons.append("模拟成交数据不完整")
    # Single-session suspensions are normal and are recorded separately; only a
    # quote gap that outlives the documented settlement window is a defect.
    if finite("unsettled_valuation_count", 0) > 0 or finite("benchmark_unsettled_valuation_count", 0) > 0:
        reasons.append("历史持仓存在超期未结算的缺失估值，停牌或退市处理不完整")
    if reasons:
        return {"status": "insufficient_data", "reasons": reasons}
    checks = {
        "扣费累计收益未超过同费率等权基准": finite("excess_total_return") > 0,
        "平均Rank IC未为正": finite("rank_ic") > 0,
        "扣费夏普未为正": finite("strategy_sharpe_no_risk_free") > 0,
        "最大回撤超过预设研究筛选上限30%": finite("strategy_max_drawdown_net") >= -.30,
        "提高成本后的累计收益未超过对应基准": finite("stress_excess_total_return") > 0,
    }
    if "excess_total_return" in folds:
        checks["不超过一半季度取得正超额收益"] = bool((folds["excess_total_return"] > 0).mean() > .5)
    failed = [reason for reason, passed in checks.items() if not passed]
    return {"status": "failed" if failed else "passed", "reasons": failed or ["通过预设历史研究筛选；仍需前瞻验证"],
            "criteria": checks, "note": "30%回撤是本轮研究筛选值，不是用户实盘风险预算或未来亏损上限。"}


def _fee_setting(config: dict, name: str, default: float) -> float:
    """Read a fee in basis points, preferring ``[research]`` over the top level.

    ``cost_bps`` used to be read from the top-level table only, while
    ``slippage_bps`` was read from ``[research]`` first. Setting either one next
    to the other — the obvious place, since that is where ``slippage_bps``
    lives — therefore silently ignored the commission and kept the default
    10bp. Both are now resolved the same way, ``[research]`` first.
    """
    return float(config.get("research", {}).get(name, config.get(name, default)))


def _portfolio_args(config: dict, horizon: int, stress: bool = False) -> dict:
    cfg = config.get("research", {})
    factor = 2 if stress else 1
    return {"top_k": int(cfg.get("top_k", 10)), "rebalance_every": horizon,
            "cost_bps": _fee_setting(config, "cost_bps", 10.0) * factor,
            "slippage_bps": _fee_setting(config, "slippage_bps", 5.0) * factor,
            "initial_cash": float(cfg.get("initial_cash", 1_000_000)), "max_weight": float(cfg.get("max_weight", .1)),
            "hold_buffer": int(cfg.get("hold_buffer", 0)),
            "delisting_grace_sessions": int(cfg.get("delisting_grace_sessions", 60)),
            "delisting_haircut": float(cfg.get("delisting_haircut", 0.0))}


def run_research(config: dict, output_dir: Path = OUTPUT, only: list[str] | None = None) -> dict:
    panel, universe = research_panel(config)
    quality = data_quality(panel, universe)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "quality.json", quality)
    fingerprint = _fingerprint(panel)
    source_snapshot = output_dir / "source_snapshots" / fingerprint
    source_snapshot.mkdir(parents=True, exist_ok=True)
    # This workspace may not be a Git repository. Retain the exact implementation
    # and dependency lock rather than relying on a non-resolvable code hash.
    for name in ("model.py", "features.py", "execution.py", "research.py", "conditions.py", "data.py", "universe.py", "cli.py"):
        source = Path(__file__).with_name(name)
        if source.exists() and not (source_snapshot / name).exists():
            shutil.copy2(source, source_snapshot / name)
    for name in ("requirements-lock.txt", "pyproject.toml"):
        source = PROJECT_ROOT / name
        if source.exists() and not (source_snapshot / name).exists():
            shutil.copy2(source, source_snapshot / name)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, default=_json_default).encode()).hexdigest()[:16]
    if not (source_snapshot / "configs" / f"{config_hash}.json").exists():
        write_json(source_snapshot / "configs" / f"{config_hash}.json", config)
    manifest = read_json(PROJECT_ROOT / "data" / "manifest.json", {})
    write_json(source_snapshot / "data_manifest.json", manifest)
    write_json(source_snapshot / "universe.json", universe)
    planned = experiment_plan()
    if only:
        unknown = set(only) - {p["experiment_id"] for p in planned}
        if unknown:
            raise ValueError(f"Unknown experiments: {sorted(unknown)}")
        planned = [p for p in planned if p["experiment_id"] in only]
    cfg = config.get("research", {})
    evaluation_start = str(cfg.get("evaluation_start", "20210101"))
    # The feature set is part of the run-wide settings, so switching it reshapes
    # every experiment key at once: an extended-feature run can never be mistaken
    # for a cache hit on a phase-one artifact, and its budget is counted
    # separately in the ledger.
    feature_set_name, feature_columns = resolve_feature_set(cfg.get("feature_set", "base"))
    settings = {"evaluation_start": evaluation_start, "train_sessions": int(cfg.get("train_sessions", 756)),
                "valid_sessions": int(cfg.get("valid_sessions", 252)), "dataset": fingerprint,
                "costs": _portfolio_args(config, 5), "feature_names": feature_columns,
                "feature_set": feature_set_name,
                "config_id": config_hash, "source_snapshot": str(source_snapshot)}
    frozen_plan = {"frozen_at": now(), "max_experiments": EXPERIMENT_LIMIT,
                                        "settings": settings, "experiments": planned,
                                        "screening": "net excess >0, rankIC >0, Sharpe >0, drawdown >=-30%, positive quarters >50%, stress excess >0"}
    plan_hash = hashlib.sha256(json.dumps({"settings": settings, "experiments": planned}, sort_keys=True, default=_json_default).encode()).hexdigest()[:16]
    archived_plan = output_dir / "plans" / f"{plan_hash}.json"
    if not archived_plan.exists():
        write_json(archived_plan, frozen_plan)
    write_json(output_dir / "plan.json", frozen_plan)
    ledger_path = output_dir / "experiment_ledger.jsonl"
    # Budget is checked here, before the first ``started`` row is written. The
    # per-experiment check further down aborts mid-loop, which is too late: by
    # then the earlier experiments of the batch have already trained, spent
    # their budget units, and been recorded — leaving a partial run that cost
    # real budget and produced no usable comparison. Any change to a fingerprinted
    # module or to ``config.toml`` reshapes every key at once, so "a full re-run"
    # is the normal case after an engine edit and it must fail cleanly.
    attempts = _ledger_rows(ledger_path)
    started_keys = {record.get("key") for record in attempts if record.get("event") == "started"}
    pending = _uncached(planned, settings, output_dir, started_keys)
    if len(started_keys) + len(pending) > EXPERIMENT_LIMIT:
        raise RuntimeError(
            f"本次需要新训练 {len(pending)} 组，而账本已用 {len(started_keys)}/{EXPERIMENT_LIMIT}，"
            f"合计超出预算。已缓存的实验可继续读取，但这一批不会开始。"
            f"要做新实验，请先确认哪些既有结果可以放弃，或改用独立目录的研究脚本。")
    results, all_folds, all_signals = [], [], []
    prepared_features = build_features(panel, feature_set=feature_set_name)
    for spec in planned:
        key = _experiment_key(spec, settings)
        artifact = output_dir / "experiments" / spec["experiment_id"] / key
        result_path = artifact / "result.json"
        if result_path.exists():
            row = read_json(result_path)
            print(f"[cache] {spec['experiment_id']}", flush=True)
        else:
            attempts = _ledger_rows(ledger_path)
            started = [record for record in attempts if record.get("event") == "started"]
            if any(record.get("key") == key for record in started):
                # An interrupted attempt can resume, but a recorded failure is never erased.
                failures = [record for record in attempts if record.get("key") == key and record.get("event") == "failed"]
                if failures:
                    results.append({**spec, "status": "failed", "error": failures[-1].get("error"), "key": key})
                    continue
            elif len(started) >= EXPERIMENT_LIMIT:
                # The pre-flight check above should have caught this; kept as a
                # backstop in case the ledger grew from another writer since.
                raise RuntimeError("首轮24组完整实验预算已达到；现有结果已保留，不能自动增加试验。")
            else:
                _append_ledger(ledger_path, {"event": "started", "key": key, "spec": spec, "settings": settings, "at": now()})
            artifact.mkdir(parents=True, exist_ok=True)
            print(f"[train] {spec['experiment_id']} / {len(planned)} planned", flush=True)
            try:
                walk = walk_forward_predictions(panel, horizon=spec["horizon"], model_kind=spec["model_kind"],
                    params=spec["params"], evaluation_start=evaluation_start,
                    train_sessions=settings["train_sessions"], valid_sessions=settings["valid_sessions"],
                    features=prepared_features, feature_set=feature_columns)
                predictions = walk.predictions.copy()
                predictions["experiment_id"] = spec["experiment_id"]
                predictions["model_name"] = spec["model_name"]
                portfolio = simulate_portfolio(panel, predictions, **_portfolio_args(config, spec["horizon"]))
                stress = simulate_portfolio(panel, predictions, **_portfolio_args(config, spec["horizon"], stress=True))
                diagnostics = signal_diagnostics(predictions)
                daily_ic = diagnostics["daily_ic"].copy()
                daily_ic["experiment_id"] = spec["experiment_id"]
                daily_ic["horizon"] = spec["horizon"]
                daily_returns = portfolio.daily_returns.copy()
                daily_returns["experiment_id"] = spec["experiment_id"]
                folds = walk.folds.copy()
                folds["experiment_id"] = spec["experiment_id"]
                folds["horizon"] = spec["horizon"]
                folds["start_date"] = pd.to_datetime(folds["eval_start"])
                folds["end_date"] = pd.to_datetime(folds["eval_end"])
                for index, fold in folds.iterrows():
                    start = pd.to_datetime(fold.get("eval_start", fold.get("start_date")))
                    end = pd.to_datetime(fold.get("eval_end", fold.get("end_date")))
                    segment = daily_returns.loc[daily_returns.date.between(start, end)]
                    metrics = metrics_from_returns(segment)
                    for name, value in metrics.items():
                        folds.loc[index, name] = value
                    fold_ic = daily_ic.loc[daily_ic.date.between(start, end), "rank_ic"]
                    folds.loc[index, "rank_ic"] = fold_ic.mean()
                    folds.loc[index, "start_date"] = start
                    folds.loc[index, "end_date"] = end
                row = {**spec, **portfolio.metrics, "status": "completed", "key": key,
                       "artifact_dir": str(artifact), "dataset": fingerprint, "fold_count": len(folds),
                       "rank_ic": float(daily_ic.rank_ic.mean()), "completed_at": now().isoformat()}
                row["excess_total_return"] = float(row.get("strategy_total_return_net", 0)) - float(row.get("benchmark_total_return_net", 0))
                row["stress_excess_total_return"] = float(stress.metrics.get("strategy_total_return_net", 0)) - float(stress.metrics.get("benchmark_total_return_net", 0))
                row["selection_score"] = row["excess_total_return"]
                row["gate"] = research_gate(row, quality, folds)
                frame_csv(predictions, artifact / "predictions.csv")
                frame_csv(daily_returns, artifact / "daily_returns.csv")
                frame_csv(portfolio.trades, artifact / "trades.csv")
                frame_csv(stress.daily_returns, artifact / "stress_returns.csv")
                frame_csv(folds, artifact / "fold_metrics.csv")
                frame_csv(daily_ic, artifact / "signal_metrics.csv")
                frame_csv(diagnostics["quantile_returns"], artifact / "quantile_returns.csv")
                if walk.latest_model is not None:
                    joblib.dump(walk.latest_model, artifact / "last_fold_model.joblib")
                write_json(result_path, row)
                _append_ledger(ledger_path, {"event": "completed", "key": key, "at": now(), "artifact": artifact})
            except Exception as exc:
                row = {**spec, "status": "failed", "key": key, "error": str(exc)}
                write_json(artifact / "failure.json", {**row, "traceback": traceback.format_exc()})
                _append_ledger(ledger_path, {"event": "failed", "key": key, "error": str(exc), "at": now()})
                print(f"[failed] {spec['experiment_id']}: {exc}", flush=True)
        results.append(row)
        for filename, destination in (("fold_metrics.csv", all_folds), ("signal_metrics.csv", all_signals)):
            path = artifact / filename
            if path.exists():
                destination.append(pd.read_csv(path))
        frame_csv(pd.DataFrame([{k: v for k, v in item.items() if k not in {"params", "gate"}} for item in results]), output_dir / "experiments.csv")
    if only:
        # A partial command must not erase previously completed horizons for
        # exactly the same dataset, code and execution settings.
        present = {row["experiment_id"] for row in results}
        for spec in experiment_plan():
            if spec["experiment_id"] in present:
                continue
            key = _experiment_key(spec, settings)
            artifact = output_dir / "experiments" / spec["experiment_id"] / key
            if (artifact / "result.json").exists():
                results.append(read_json(artifact / "result.json"))
                for filename, destination in (("fold_metrics.csv", all_folds), ("signal_metrics.csv", all_signals)):
                    destination.append(pd.read_csv(artifact / filename))
        frame_csv(pd.DataFrame([{k: v for k, v in item.items() if k not in {"params", "gate"}} for item in results]), output_dir / "experiments.csv")
    completed = [row for row in results if row.get("status") == "completed"]
    if all_folds:
        frame_csv(pd.concat(all_folds, ignore_index=True), output_dir / "fold_metrics.csv")
    if all_signals:
        frame_csv(pd.concat(all_signals, ignore_index=True), output_dir / "signal_metrics.csv")
    if not completed:
        write_json(output_dir / "summary.json", {"generated_at": now(), "status": "failed", "research_gate": {"status": "insufficient_data", "reasons": ["没有成功的完整实验"]}})
        raise RuntimeError("没有实验成功，请查看 experiments/*/failure.json；失败记录已保留。")
    selected = {}
    for horizon in (5, 10, 20):
        options = [row for row in completed if row["horizon"] == horizon]
        if options:
            selected[str(horizon)] = max(options, key=lambda row: row.get("selection_score", -np.inf))
    main = selected.get("5", completed[0])
    for filename in ("daily_returns.csv", "predictions.csv", "trades.csv", "quantile_returns.csv", "stress_returns.csv"):
        path = Path(main["artifact_dir"]) / filename
        if path.exists():
            shutil.copy2(path, output_dir / filename)
    summary = {"generated_at": now(), "status": "completed", "dataset": fingerprint,
               "selected_experiment": main["experiment_id"], "selected_by_horizon": selected,
               "research_gate": main["gate"], "data_quality": quality,
               "completed_experiments": len(completed), "failed_experiments": len(results) - len(completed),
               "experiment_budget": EXPERIMENT_LIMIT, "comparison_period": "已用于模型选择的历史滚动评估，非最终未见测试",
               "model_version": fingerprint, "metrics": main}
    write_json(output_dir / "summary.json", summary)
    generate_latest(config, output_dir)
    return read_json(output_dir / "summary.json")


def metrics_from_returns(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {}
    net = pd.to_numeric(frame["net_return"], errors="coerce").fillna(0)
    equity = pd.concat([pd.Series([1.0]), (1 + net).cumprod().reset_index(drop=True)], ignore_index=True)
    bench_name = "benchmark_net_return" if "benchmark_net_return" in frame else "universe_equal_weight_return"
    benchmark = float((1 + frame[bench_name]).prod() - 1) if bench_name in frame else 0
    volatility = float(net.std(ddof=1))
    return {"strategy_total_return_net": float(equity.iloc[-1] - 1), "benchmark_total_return_net": benchmark,
            "excess_total_return": float(equity.iloc[-1] - 1) - benchmark,
            "max_drawdown": float((equity / equity.cummax() - 1).min()),
            "strategy_sharpe_no_risk_free": float(net.mean() / volatility * np.sqrt(252)) if volatility > 0 else 0}


def generate_latest(config: dict, output_dir: Path = OUTPUT) -> pd.DataFrame:
    summary = read_json(output_dir / "summary.json", {})
    selected = summary.get("selected_by_horizon", {})
    if not selected:
        raise ValueError("先运行 research，才能为各预测周期选择和保存研究模型。")
    panel, universe = research_panel(config)
    # The selected experiments were trained on whatever feature set the run was
    # frozen with; read it back from that run rather than from today's config,
    # so a later config edit cannot silently score a wider set with a model
    # fitted on the narrow one.
    frozen = read_json(output_dir / "plan.json", {}).get("settings", {})
    feature_columns = list(frozen.get("feature_names") or FEATURES)
    features = build_features(panel, feature_set=feature_columns)
    signal_date = pd.Timestamp(panel.date.max())
    latest = features.loc[features.date == signal_date].dropna(subset=feature_columns).copy()
    if latest.empty:
        raise ValueError("最新已完成交易日没有足够有效特征，不能用更早日期冒充最新预测。")
    quality = data_quality(panel, universe)
    dataset_version = _fingerprint(panel)
    execution_date = next_execution_date(signal_date)
    names = universe.get("security_names", {})
    names = dict(names) if isinstance(names, dict) else {}
    names_path = PROJECT_ROOT / "data" / "stock_basic.csv"
    if names_path.exists():
        current_names = pd.read_csv(names_path, dtype=str)
        if {"code", "code_name"}.issubset(current_names):
            # Current names are presentation metadata only, never model inputs.
            for row in current_names.loc[current_names["code"].str.match(r"^(sz|sh|bj)\.", na=False)].to_dict("records"):
                symbol = row["code"].split(".")[-1]
                if symbol in names:
                    names[symbol] = row["code_name"]
    frames = []
    for horizon_text, choice in selected.items():
        horizon = int(horizon_text)
        dataset = build_dataset(panel, horizon=horizon, feature_set=feature_columns)
        mature = dataset.loc[pd.to_datetime(dataset.label_end_date) <= signal_date]
        dates = pd.DatetimeIndex(mature.date.unique()).sort_values()
        research_config = config.get("research", {})
        valid_n = min(int(research_config.get("valid_sessions", 252)), max(40, len(dates) // 5))
        valid_start = dates[-valid_n]
        train = mature.loc[(mature.date < valid_start) & (pd.to_datetime(mature.label_end_date) < valid_start)]
        train_dates = pd.DatetimeIndex(train.date.unique()).sort_values()
        train_n = int(research_config.get("train_sessions", 756))
        if len(train_dates) > train_n:
            train = train.loc[train.date >= train_dates[-train_n]]
        valid = mature.loc[mature.date >= valid_start]
        fitted = fit_model(train, valid, model_kind=choice["model_kind"],
                           params=choice.get("params"), horizon=horizon,
                           feature_names=feature_columns)
        # Same dates/row counts are not sufficient identity after price revisions.
        fitted.version = hashlib.sha256((fitted.version + dataset_version).encode()).hexdigest()[:20]
        scores = predict_scores(fitted, latest)
        scores["symbol"] = scores.symbol.astype(str).str.zfill(6)
        scores["rank"] = scores.score.rank(ascending=False, method="first").astype(int)
        scores["percentile"] = scores.score.rank(pct=True) * 100
        scores["horizon"] = horizon
        scores["name"] = scores.symbol.map(lambda symbol: names.get(symbol, symbol))
        scores["signal_date"] = signal_date
        scores["earliest_execution_date"] = execution_date
        scores["planned_exit_date"] = next_execution_date(signal_date, horizon + 1)
        scores["model_name"] = choice["model_name"]
        scores["model_version"] = getattr(fitted, "version", summary.get("model_version"))
        scores["data_age_days"] = max(0, (now().date() - signal_date.date()).days)
        scores["data_age_sessions"] = quality["data_age_sessions"]
        scores["is_stale"] = quality["is_stale"]
        scores["status"] = "研究候选"
        scores["entry_condition"] = (
            "研究筛选通过、排名在前" + str(int(config.get("research", {}).get("top_k", 10)))
            + "且分数>0、信号未过期；次日须有正常交易的未复权开盘价，非风险警示且未触及买入涨停限制，现金和仓位允许"
        )
        scores["invalidation_condition"] = "行情更新后排名或分数不再满足；信号过期、交易状态异常、风险警示、执行报价不可用或无法成交时等待并重新评估"
        scores["execution_checked"] = False
        scores["signal_context"] = scores.apply(
            lambda row: f"过去20日{row['ret_20']:.1%}，近5日{row['ret_5']:.1%}，20日量比{row['volume_ratio_20']:.2f}；仅解释已观测特征", axis=1)
        scores["risk_notes"] = "相对排序不代表绝对上涨；实际开盘和流动性尚待核对；公司行动、退市回收及日线成交存在模拟限制"
        scores["reason"] = "收盘后研究排序；下一交易日仍须检查成交价、交易状态与风险条件"
        gate = research_gate(choice, quality, pd.read_csv(Path(choice["artifact_dir"]) / "fold_metrics.csv"))
        choice["gate"] = gate
        scores["research_gate"] = gate["status"]
        if gate["status"] != "passed":
            scores["status"] = "等待"
            scores["reason"] = "研究筛选尚未通过：" + "；".join(gate.get("reasons", [])[:3])
        top_k = int(config.get("research", {}).get("top_k", 10))
        low = (scores["rank"] > top_k) | (scores["score"] <= 0)
        scores.loc[low, "status"] = "等待"
        scores.loc[low, "reason"] = "相对排序或分数未达到候选条件；相对强弱不代表绝对盈利"
        if execution_date is None or not quality["execution_data_complete"]:
            scores["status"] = "数据不足"
        if quality["is_stale"]:
            scores["status"] = "失效"
        price_cols = ["symbol", "raw_close", "volatility_20", "tradestatus", "is_st"]
        add_cols = [c for c in price_cols if c in latest and c not in scores and c != "symbol"]
        if add_cols:
            scores = scores.merge(latest[["symbol", *add_cols]], on="symbol", how="left")
        if "tradestatus" in scores:
            stopped = pd.to_numeric(scores.tradestatus, errors="coerce").ne(1)
            scores.loc[stopped, "status"] = "等待"
            scores.loc[stopped, "reason"] = "最近交易状态非正常，须等待恢复交易并重新计算信号"
        if "is_st" in scores:
            st = pd.to_numeric(scores.is_st, errors="coerce").eq(1)
            scores.loc[st, "status"] = "等待"
            scores.loc[st, "reason"] = "风险警示证券不进入当前新买入候选"
        model_dir = output_dir / "models"
        model_dir.mkdir(exist_ok=True)
        version = str(scores.model_version.iloc[0]) if len(scores) else "empty"
        model_path = model_dir / f"{choice['experiment_id']}_{version}.joblib"
        if not model_path.exists():
            joblib.dump(fitted, model_path)
        write_json(model_path.with_suffix(".json"), {"experiment": choice, "as_of": signal_date,
                   "train_dates": [train.date.min(), train.date.max()], "train_label_end": train.label_end_date.max(),
                   "valid_dates": [valid.date.min(), valid.date.max()], "valid_label_end": valid.label_end_date.max(),
                   "trained_until": fitted.trained_until, "validation_until": fitted.validation_until, "features": FEATURES,
                   "data_version": dataset_version, "model_path": model_path,
                   "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(), "gate": gate})
        frames.append(scores)
    result = pd.concat(frames, ignore_index=True).sort_values(["horizon", "rank"])
    # A live signal file must never contain realized future outcomes.
    result = result.drop(columns=[c for c in result if c.startswith("label_") or c in {"target", "next_return"}], errors="ignore")
    frame_csv(result, output_dir / "latest_candidates.csv")
    summary["latest_signal_date"] = signal_date
    summary["latest_generated_at"] = now()
    summary["data_quality"] = quality
    main_choice = next((choice for choice in selected.values() if choice["experiment_id"] == summary.get("selected_experiment")), None)
    if main_choice:
        summary["research_gate"] = main_choice["gate"]
    write_json(output_dir / "quality.json", quality)
    write_json(output_dir / "summary.json", summary)
    return result


def record_forecast(output_dir: Path = OUTPUT, paper_dir: Path | None = None) -> Path:
    paper_dir = paper_dir or PROJECT_ROOT / "outputs" / "paper"
    source = output_dir / "latest_candidates.csv"
    if not source.exists():
        raise FileNotFoundError("先运行 research 或 predict 生成最新候选。")
    content = source.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    snapshot_id = digest[:20]
    snapshot_dir = paper_dir / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    destination = snapshot_dir / f"{snapshot_id}.json"
    frame = pd.read_csv(source, dtype={"symbol": str})
    recorded_at = now().isoformat()
    rows = frame.astype(object).where(pd.notna(frame), None).to_dict("records")
    payload = {"snapshot_id": snapshot_id, "content_sha256": digest, "recorded_at": recorded_at,
               "summary": read_json(output_dir / "summary.json", {}), "signals": rows}
    if destination.exists():
        existing = read_json(destination)
        if existing.get("content_sha256") != digest or existing.get("signals") != rows:
            raise ValueError(f"前瞻快照损坏或内容冲突，保留原文件待检查：{destination}")
    else:
        serialized = json.dumps(payload, ensure_ascii=False, default=_json_default, allow_nan=False)
        temporary = snapshot_dir / f".{snapshot_id}.{uuid.uuid4().hex}.tmp"
        temporary.write_text(serialized, encoding="utf-8")
        try:
            # Same-volume hard link publishes the complete file atomically and
            # fails if a snapshot with this identity already exists.
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    # Rebuild the derived index from immutable sources, also recovering an
    # interrupted previous CSV update without duplicating any records.
    index_rows = []
    for path in sorted(snapshot_dir.glob("*.json")):
        saved = read_json(path)
        index_rows.extend({**signal, "snapshot_id": saved["snapshot_id"], "recorded_at": saved["recorded_at"]} for signal in saved["signals"])
    frame_csv(pd.DataFrame(index_rows), paper_dir / "forecasts.csv")
    return destination


def check_entries(config: dict, output_dir: Path = OUTPUT) -> pd.DataFrame:
    """Check an existing close signal against currently available opening quotes.

    This creates a separate observation and never rewrites a frozen prediction.
    Current-day opening quotes may be used without using that day's close.
    """
    from .conditions import evaluate_entry
    candidates_path = output_dir / "latest_candidates.csv"
    if not candidates_path.exists():
        raise FileNotFoundError("请先运行 research 或 predict 生成研究候选。")
    candidates = pd.read_csv(candidates_path, dtype={"symbol": str})
    symbols, _ = get_universe(config)
    quotes = load_panel(symbols=symbols, start_date=config.get("start_date"), end_date=now().strftime("%Y%m%d"))
    # Read only the opening information; closing high/low/volume are deliberately
    # absent from the condition checker and cannot change the decision.
    opening_columns = [c for c in ("symbol", "date", "raw_open", "raw_preclose", "tradestatus", "is_st", "downloaded_at") if c in quotes]
    lookup = quotes[opening_columns].set_index(["symbol", "date"])
    policy = {**_portfolio_args(config, 5), "top_k": int(config.get("research", {}).get("top_k", 10))}
    rows = []
    for signal in candidates.to_dict("records"):
        date = pd.to_datetime(signal.get("earliest_execution_date"), errors="coerce")
        key = (str(signal["symbol"]).zfill(6), date)
        quote = None
        if key in lookup.index:
            quote = lookup.loc[key].to_dict()
            quote["date"] = date
            if pd.notna(quote.get("downloaded_at")):
                quote["available_at"] = quote["downloaded_at"]
        checked = evaluate_entry(signal, quote, now(), policy)
        row = {**signal, **{key: value for key, value in checked.items() if key not in {"status", "reason", "condition_details"}},
               "entry_status": checked["status"], "entry_reason": checked["reason"],
               "condition_details_json": json.dumps(checked.get("condition_details", {}), ensure_ascii=False)}
        rows.append(row)
    result = pd.DataFrame(rows)
    frame_csv(result, output_dir / "entry_checks.csv")
    # Store each as-of check separately; it must never alter the recorded signal.
    if not result.empty:
        payload = {"checked_at": now(), "scope": "模拟条件核对，原信号保持不变，无真实订单",
                   "checks": result.astype(object).where(pd.notna(result), None).to_dict("records")}
        serialized = json.dumps(payload, ensure_ascii=False, default=_json_default, allow_nan=False)
        identity = hashlib.sha256(serialized.encode()).hexdigest()[:20]
        checks_dir = PROJECT_ROOT / "outputs" / "paper" / "entry_checks"
        checks_dir.mkdir(parents=True, exist_ok=True)
        temporary = checks_dir / f".{uuid.uuid4().hex}.tmp"
        temporary.write_text(serialized, encoding="utf-8")
        try:
            os.link(temporary, checks_dir / f"{identity}.json")
        finally:
            temporary.unlink(missing_ok=True)
    return result


def replay_forecasts(config: dict, paper_dir: Path | None = None) -> pd.DataFrame:
    paper_dir = paper_dir or PROJECT_ROOT / "outputs" / "paper"
    snapshots = sorted((paper_dir / "snapshots").glob("*.json"))
    if not snapshots:
        raise FileNotFoundError("尚无前瞻记录，请先运行 paper-record。")
    panel, _ = research_panel(config)
    lookup = panel.set_index(["symbol", "date"])
    rows = []
    for path in snapshots:
        snapshot = read_json(path)
        recorded = pd.Timestamp(snapshot["recorded_at"])
        for signal in snapshot["signals"]:
            symbol = str(signal["symbol"]).zfill(6)
            start = pd.to_datetime(signal.get("earliest_execution_date"), errors="coerce")
            end = pd.to_datetime(signal.get("planned_exit_date"), errors="coerce")
            item = {"snapshot_id": snapshot["snapshot_id"], "recorded_at": recorded,
                    "signal_date": signal.get("signal_date"), "symbol": symbol, "horizon": signal["horizon"],
                    "original_status": signal.get("status"), "research_gate": signal.get("research_gate"),
                    "is_actionable": signal.get("status") == "条件满足" and signal.get("research_gate") == "passed",
                    "entry_date": start, "exit_date": end, "status": "等待未来行情", "realized_return": None,
                    "execution": "信号观察收益，不代表真实订单或成交回测"}
            if pd.isna(start) or pd.isna(end):
                item["status"] = "交易日历不足"
            elif recorded.tz_convert(SHANGHAI).tz_localize(None) >= start + pd.Timedelta(hours=9, minutes=30):
                item["status"] = "事后记录，不计作前瞻样本"
            elif (symbol, start) in lookup.index and (symbol, end) in lookup.index:
                first = lookup.loc[(symbol, start)]
                last = lookup.loc[(symbol, end)]
                if first.get("tradestatus", 0) != 1 or last.get("tradestatus", 0) != 1:
                    item["status"] = "到期但交易状态不可执行"
                elif float(first.open) > 0 and float(last.open) > 0:
                    item["realized_return"] = float(last.open / first.open - 1)
                    item["status"] = "已到期（观察收益）"
            elif end <= panel.date.max():
                item["status"] = "已到期但缺少对应行情，不能计算收益"
            rows.append(item)
    result = pd.DataFrame(rows)
    frame_csv(result, paper_dir / "replay.csv")
    return result
