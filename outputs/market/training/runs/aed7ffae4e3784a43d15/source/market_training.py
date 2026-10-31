"""Versioned signal research over all verified local market partitions.

Coverage is reported separately from model execution. This module deliberately
does not promote a signal-only study to an investable full-market strategy.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import traceback

import joblib
import numpy as np
import pandas as pd

from .data import PROJECT_ROOT
from .features import FEATURES, build_features, build_labels
from .model import fit_model, predict_scores, signal_diagnostics

SHANGHAI = timezone(timedelta(hours=8))
DEFAULT_SETTINGS = {"train_sessions": 756, "valid_sessions": 252,
                    "evaluation_quarters": 4, "horizons": [5, 10, 20],
                    "min_train_sessions": 252, "max_prepared_gib": 6.0,
                    "params": {"num_leaves": 15, "learning_rate": 0.03}}


def clock() -> datetime:
    return datetime.now(SHANGHAI)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str,
                                    allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def calendar(root: Path, through: pd.Timestamp) -> pd.DatetimeIndex:
    frame = pd.read_csv(root / "data/calendar.csv")
    mask = pd.to_numeric(frame.is_trading_day, errors="coerce").eq(1)
    dates = pd.DatetimeIndex(pd.to_datetime(frame.loc[mask, "date"])).sort_values().unique()
    return dates[dates <= through]


def listing_filter(frame: pd.DataFrame, security: dict) -> pd.DataFrame:
    """Use listing intervals as source metadata, never today's status as a past filter."""
    listed = pd.to_datetime(security.get("ipo_date", security.get("list_date")), errors="coerce")
    retired = pd.to_datetime(security.get("out_date", security.get("delist_date")), errors="coerce")
    if pd.isna(listed):
        raise ValueError("missing verified-format listing date")
    output = frame.loc[pd.to_datetime(frame.date) >= listed].copy()
    if pd.notna(retired):
        output = output.loc[pd.to_datetime(output.date) < retired]
    return output


def prepare_samples(root: Path, coverage: dict, settings: dict,
                    through: pd.Timestamp) -> tuple[pd.DataFrame, pd.DatetimeIndex, dict]:
    dates = calendar(root, through)
    if len(dates) < settings["min_train_sessions"] + settings["valid_sessions"] + 70:
        raise ValueError("不足以进行隔离标签的训练、验证和季度评估")
    eval_start = (dates[-1].to_period("Q") - settings["evaluation_quarters"]).start_time
    prior = dates[dates < eval_start]
    lookback = settings["train_sessions"] + settings["valid_sessions"] + 60 + 2 * max(settings["horizons"]) + 5
    first = prior[max(0, len(prior) - lookback)] if len(prior) else dates[0]
    dates = dates[dates >= first]
    master_bytes = (root / "data/market/securities.csv").read_bytes()
    master_hash = hashlib.sha256(master_bytes).hexdigest()
    securities = pd.read_csv(io.BytesIO(master_bytes), dtype=str).fillna("")
    if "security_id" not in securities or securities.security_id.duplicated().any():
        raise ValueError("证券主表缺少唯一的交易所证券ID")
    metadata = securities.set_index("security_id").to_dict("index")
    cache = root / "data/market/features"
    cache.mkdir(parents=True, exist_ok=True)
    feature_code = file_hash(Path(__file__).with_name("features.py"))
    preparation_code = file_hash(Path(__file__))
    prepared, sources, rejected, total_bytes = [], [], [], 0
    as_of = dates[-1]
    for entry in coverage.get("securities", []):
        sid = str(entry.get("security_id", ""))
        if sid not in metadata or not entry.get("path"):
            continue
        path = Path(entry["path"])
        if not path.is_absolute():
            path = root / path
        if not path.resolve().is_relative_to((root / "data/market").resolve()):
            raise ValueError("行情分区路径超出二期数据目录")
        if not path.exists():
            rejected.append({"security_id": sid, "reason": "partition missing"})
            continue
        identity = file_hash(path)
        membership = {name: metadata[sid].get(name) for name in ("ipo_date", "out_date", "list_date", "delist_date")}
        key = hashlib.sha256(json.dumps([sid, identity, str(first), str(as_of), membership,
                                         settings["horizons"], feature_code, preparation_code]).encode()).hexdigest()[:24]
        feature_path = cache / f"{key}.parquet"
        try:
            if feature_path.exists():
                ready = pd.read_parquet(feature_path)
            else:
                # Parquet date filters keep full-market preparation bounded to the research window.
                bars = pd.read_parquet(path, filters=[("date", ">=", first), ("date", "<=", as_of)])
                if bars.empty:
                    raise ValueError("研究窗口内无行情")
                bars["date"] = pd.to_datetime(bars.date)
                bars = listing_filter(bars, metadata[sid])
                if bars.empty:
                    raise ValueError("无上市区间内行情")
                bars["symbol"] = sid
                bars.attrs["market_calendar"] = dates
                ready = build_features(bars)[["date", "symbol", *FEATURES]].copy()
                for horizon in settings["horizons"]:
                    labels = build_labels(bars, horizon).drop(columns=["target", "horizon"])
                    labels = labels.rename(columns={name: f"{name}_{horizon}" for name in
                                                    ("next_return", "label_start_date", "label_end_date")})
                    ready = ready.merge(labels, on=["date", "symbol"], how="left", validate="one_to_one")
                if ready.empty:
                    raise ValueError("历史预热或交易状态不足，尚无有效特征")
                for column in FEATURES + [f"next_return_{h}" for h in settings["horizons"]]:
                    ready[column] = ready[column].astype("float32")
                temporary = feature_path.with_suffix(".tmp.parquet")
                ready.to_parquet(temporary, index=False)
                temporary.replace(feature_path)
            total_bytes += int(ready.memory_usage(deep=True).sum())
            if total_bytes > settings["max_prepared_gib"] * 1024**3:
                raise MemoryError("准备样本超过预设内存预算，须缩短窗口或进一步分区")
            if file_hash(path) != identity:
                raise ValueError("行情在准备期间更新，等待下载完成后再训练此分区")
            prepared.append(ready)
            sources.append({"security_id": sid, "path": str(path), "sha256": identity,
                            "feature_rows": len(ready), "feature_cache": str(feature_path)})
        except MemoryError:
            raise
        except Exception as error:
            rejected.append({"security_id": sid, "reason": f"{type(error).__name__}: {error}"})
    if not prepared:
        raise ValueError("没有符合特征和历史上市区间要求的本地证券")
    data = pd.concat(prepared, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    data["symbol"] = data.symbol.astype("category")
    # Cross-sectional targets must be computed across securities, not once per file.
    for horizon in settings["horizons"]:
        column = f"next_return_{horizon}"
        data[f"target_{horizon}"] = (data[column] - data.groupby("date")[column].transform("mean")).astype("float32")
    return data, dates, {"sources": sources, "rejected": rejected, "estimated_prepared_bytes": total_bytes,
                         "feature_ready_securities": len(sources), "evaluation_start": str(eval_start.date()),
                         "window_start": str(first.date()), "signal_date": str(as_of.date()),
                         "securities_sha256": master_hash}


def horizon_frame(data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    names = ["next_return", "label_start_date", "label_end_date", "target"]
    frame = data[["date", "symbol", *FEATURES, *[f"{name}_{horizon}" for name in names]]].copy()
    frame = frame.rename(columns={f"{name}_{horizon}": name for name in names})
    frame["horizon"] = horizon
    return frame


def split_before(data: pd.DataFrame, dates: pd.DatetimeIndex, boundary: pd.Timestamp,
                 settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    prior = dates[dates < boundary]
    valid_count = settings["valid_sessions"]
    if len(prior) < valid_count + settings["min_train_sessions"]:
        raise ValueError("评估段前没有足够训练及验证交易日")
    valid_start = prior[-valid_count]
    train_start = prior[max(0, len(prior) - valid_count - settings["train_sessions"])]
    training = data.loc[data.date.between(train_start, valid_start, inclusive="left")
                        & (data.label_end_date < valid_start)].dropna(subset=["target"])
    validation = data.loc[data.date.between(valid_start, boundary, inclusive="left")
                          & (data.label_end_date < boundary)].dropna(subset=["target"])
    return training, validation


def train_horizon(data: pd.DataFrame, dates: pd.DatetimeIndex, horizon: int, settings: dict,
                  evaluation_start: str) -> tuple[object, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    frame = horizon_frame(data, horizon)
    predictions, folds = [], []
    for period in pd.period_range(pd.Timestamp(evaluation_start).to_period("Q"), dates[-1].to_period("Q"), freq="Q"):
        evaluation = frame.loc[frame.date.between(period.start_time, period.end_time)
                                & (frame.label_end_date <= dates[-1])].dropna(subset=["target"])
        if evaluation.empty:
            continue
        boundary = evaluation.date.min()
        training, validation = split_before(frame, dates, boundary, settings)
        model = fit_model(training, validation, params=settings["params"], horizon=horizon)
        scored = predict_scores(model, evaluation)
        predictions.append(scored[["date", "symbol", "score", "next_return", "target", "horizon", "model_version"]])
        folds.append({"eval_start": str(boundary.date()), "eval_end": str(evaluation.date.max().date()),
                      "train_label_max": str(training.label_end_date.max().date()),
                      "valid_start": str(validation.date.min().date()),
                      "valid_label_max": str(validation.label_end_date.max().date()),
                      "train_rows": len(training), "valid_rows": len(validation), "eval_rows": len(evaluation)})
    if len(folds) < 4:
        raise ValueError("至少需要四个季度段的历史信号评估")
    mature = frame.loc[(frame.label_end_date <= dates[-1]) & frame.target.notna()]
    mature_dates = pd.DatetimeIndex(mature.date.unique()).sort_values()
    valid_start = mature_dates[-settings["valid_sessions"]]
    training = mature.loc[(mature.date < valid_start) & (mature.label_end_date < valid_start)]
    training_dates = pd.DatetimeIndex(training.date.unique()).sort_values()
    if training_dates.empty:
        raise ValueError("成熟样本不足以形成最近训练段")
    training = training.loc[training.date >= training_dates[max(0, len(training_dates) - settings["train_sessions"])]]
    validation = mature.loc[mature.date >= valid_start]
    model = fit_model(training, validation, params=settings["params"], horizon=horizon)
    latest = predict_scores(model, frame.loc[frame.date == dates[-1]])
    fitted_scope = {"train_rows": len(training), "valid_rows": len(validation),
                    "train_securities": int(training.symbol.nunique()), "valid_securities": int(validation.symbol.nunique()),
                    "train_start": str(training.date.min().date()), "valid_start": str(validation.date.min().date()),
                    "train_label_max": str(training.label_end_date.max().date()),
                    "valid_label_max": str(validation.label_end_date.max().date())}
    return model, pd.concat(predictions, ignore_index=True), pd.DataFrame(folds), latest, fitted_scope


def ledger_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def append_ledger(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


@contextmanager
def training_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        os.write(descriptor, str(os.getpid()).encode())
        os.close(descriptor)
        yield
    finally:
        path.unlink(missing_ok=True)


def run_training(root: Path = PROJECT_ROOT, settings: dict | None = None) -> dict:
    root = Path(root)
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    output = root / "outputs/market/training"
    output.mkdir(parents=True, exist_ok=True)
    with training_lock(output / ".run.lock"):
        if shutil.disk_usage(root).free < 20 * 1024**3:
            raise RuntimeError("D盘可用空间不足20GiB，保留现有数据并停止新训练")
        coverage = json.loads((root / "outputs/market/coverage.json").read_text(encoding="utf-8"))
        today = pd.Timestamp(clock().date())
        completed = today - pd.Timedelta(days=1) if clock().hour < 16 else today
        reported = pd.Timestamp(coverage.get("as_of", completed))
        if reported.tzinfo is not None:
            reported = reported.tz_convert(SHANGHAI).tz_localize(None)
        available_dates = [pd.Timestamp(row["end_date"]) for row in coverage.get("securities", []) if row.get("end_date")]
        through = min(reported.normalize(), completed, max(available_dates) if available_dates else completed)
        print("[prepare] reading verified local market partitions", flush=True)
        data, dates, preparation = prepare_samples(root, coverage, settings, through)
        code_hashes = {name: file_hash(Path(__file__).with_name(name)) for name in
                       ("market_training.py", "model.py", "features.py", "data.py", "execution.py", "__init__.py")}
        source_identity = [{field: source[field] for field in ("security_id", "sha256", "feature_rows")}
                           for source in preparation["sources"]]
        identity = {"settings": settings, "sources": source_identity, "calendar": dates.strftime("%Y-%m-%d").tolist(),
                    "code": code_hashes, "securities_sha256": preparation["securities_sha256"]}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        run_dir = output / "runs" / key
        run_dir.mkdir(parents=True, exist_ok=True)
        if file_hash(root / "data/market/securities.csv") != preparation["securities_sha256"]:
            raise RuntimeError("准备期间证券主表改变，须在数据更新结束后重试")
        if not (run_dir / "securities.csv").exists():
            shutil.copy2(root / "data/market/securities.csv", run_dir / "securities.csv")
        write_json(run_dir / "coverage.json", coverage)
        snapshots = run_dir / "data_snapshots"
        snapshots.mkdir(exist_ok=True)
        for source in preparation["sources"]:
            partition = Path(source["path"])
            snapshot = snapshots / f"{source['security_id'].replace(':', '_')}_{source['sha256'][:16]}.parquet"
            if not snapshot.exists():
                try:
                    os.link(partition, snapshot)
                except OSError:
                    shutil.copy2(partition, snapshot)
            if file_hash(snapshot) != source["sha256"]:
                raise RuntimeError("数据快照与准备时校验值不同，须等待下载完成后重试")
            source["snapshot_path"] = str(snapshot)
        write_json(run_dir / "plan.json", {"frozen_at": clock(), "identity": identity,
                   "scope": "all currently downloaded feature-ready partitions; signal study only"})
        shutil.copy2(root / "data/calendar.csv", run_dir / "calendar.csv")
        source_dir = run_dir / "source"
        source_dir.mkdir(exist_ok=True)
        for name in code_hashes:
            target = source_dir / name
            if not target.exists():
                shutil.copy2(Path(__file__).with_name(name), target)
        for name in ("requirements-lock.txt", "pyproject.toml"):
            if not (source_dir / name).exists():
                shutil.copy2(root / name, source_dir / name)
        write_json(run_dir / "preparation.json", preparation)
        ledger = root / "outputs/research/experiment_ledger.jsonl"
        results, latest_frames = {}, []
        for horizon in settings["horizons"]:
            write_json(output / "status.json", {"status": "training", "horizon": horizon,
                       "completed_horizons": list(results), "data_fingerprint": key, "updated_at": clock()})
            artifact = run_dir / f"h{horizon}"
            result_file = artifact / "result.json"
            experiment_id = f"market_signal_lightgbm15_h{horizon}"
            experiment_key = f"market-{key}-h{horizon}"
            if result_file.exists():
                result = json.loads(result_file.read_text(encoding="utf-8"))
                print(f"[cache] {experiment_id}", flush=True)
            else:
                attempts = ledger_rows(ledger)
                if any(row.get("key") == experiment_key and row.get("event") == "failed" for row in attempts):
                    raise RuntimeError("已记录失败实验不得自动重新记账或覆盖")
                started = any(row.get("key") == experiment_key and row.get("event") == "started" for row in attempts)
                if not started:
                    if sum(row.get("event") == "started" for row in attempts) >= 24:
                        raise RuntimeError("24组生产实验预算已用完，保留全部记录")
                    append_ledger(ledger, {"event": "started", "key": experiment_key, "at": clock(),
                                          "spec": {"experiment_id": experiment_id, "horizon": horizon, "scope": "market_signal"}, "settings": settings})
                artifact.mkdir(parents=True, exist_ok=True)
                try:
                    print(f"[train] {experiment_id}; securities={preparation['feature_ready_securities']}", flush=True)
                    model, predictions, folds, latest, fitted_scope = train_horizon(data, dates, horizon, settings, preparation["evaluation_start"])
                    model.version = hashlib.sha256((model.version + key).encode()).hexdigest()[:20]
                    diagnostics = signal_diagnostics(predictions)
                    latest = latest[["date", "symbol", "score"]].copy()
                    latest["security_id"] = latest["symbol"].astype(str)
                    latest["exchange"] = latest.security_id.str.split(":").str[0]
                    latest["symbol"] = latest.security_id.str.split(":").str[1]
                    names = pd.read_csv(run_dir / "securities.csv", dtype=str).set_index("security_id")
                    latest["name"] = latest.security_id.map(names["name"] if "name" in names else names["code_name"])
                    latest["horizon"] = horizon
                    latest["rank"] = latest.score.rank(ascending=False, method="first").astype(int)
                    latest["signal_date"] = dates[-1].strftime("%Y-%m-%d")
                    latest["model_version"] = model.version
                    latest["status"] = "研究观察"
                    latest["reason"] = "覆盖和组合成本验证未完成；相对排序，不构成买入条件满足"
                    model_path = artifact / "model.joblib"
                    joblib.dump(model, model_path)
                    predictions.to_parquet(artifact / "evaluation_predictions.parquet", index=False)
                    csv(folds, artifact / "folds.csv")
                    csv(diagnostics["daily_ic"], artifact / "signal_metrics.csv")
                    csv(diagnostics["quantile_returns"], artifact / "quantile_returns.csv")
                    csv(latest, artifact / "latest_predictions.csv")
                    ic = diagnostics["daily_ic"].rank_ic.dropna()
                    result = {"status": "completed", "horizon": horizon, "experiment_id": experiment_id,
                              "data_fingerprint": key, "model_version": model.version, "model_sha256": file_hash(model_path),
                              "trained_until": model.trained_until, "validation_until": model.validation_until,
                              "folds": len(folds), "evaluation_rows": len(predictions),
                              "rank_ic": float(ic.mean()) if len(ic) else None,
                              "latest_rows": len(latest), "artifact_dir": str(artifact), "completed_at": clock(),
                              "fitted_scope": fitted_scope,
                              "research_gate": "insufficient_data", "return_scope": "individual gross forward labels; no portfolio return claim"}
                    write_json(result_file, result)
                    append_ledger(ledger, {"event": "completed", "key": experiment_key, "at": clock(), "artifact": str(artifact)})
                except Exception as error:
                    write_json(artifact / "failure.json", {"error": str(error), "traceback": traceback.format_exc(), "at": clock()})
                    append_ledger(ledger, {"event": "failed", "key": experiment_key, "at": clock(), "error": str(error)})
                    raise
            results[str(horizon)] = result
            latest_frames.append(pd.read_csv(artifact / "latest_predictions.csv", dtype={"symbol": str}))
            gc.collect()
        latest = pd.concat(latest_frames, ignore_index=True)
        csv(latest, output / "latest_predictions.csv")
        summary = {"status": "completed_signal_research", "generated_at": clock(), "data_fingerprint": key,
                   "research_gate": "insufficient_data", "run_dir": str(run_dir), "horizons": results,
                   "signal_date": dates[-1].strftime("%Y-%m-%d"), "prediction_rows": len(latest),
                   "coverage": {"inventory_count": coverage.get("inventory_count"), "available_count": coverage.get("available_count"),
                                "feature_ready_securities": preparation["feature_ready_securities"], "by_exchange": coverage.get("by_exchange"),
                                "full_market_verified": coverage.get("full_market_verified", False)},
                   "ai_events_used_for_training": False,
                   "limitations": ["只覆盖本次实际取得并具备历史特征的证券；名录数不等于已训练数量。",
                                   "历史代码映射、全市场历史资格及退市结算仍有未验证部分。",
                                   "此阶段评估排序信号，尚未验证全市场可投资基准、成本与成交，所有输出仅为研究观察。",
                                   "AI事件先独立前瞻记录，未用现代模型的历史解读冒充无污染训练特征。"]}
        write_json(run_dir / "summary.json", summary)
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "completed", "completed_horizons": list(results),
                   "data_fingerprint": key, "updated_at": clock()})
        return summary
