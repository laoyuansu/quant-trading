"""第 8 轮：refit 黑箱——分数量能否复现，2024 那次 refit 改了什么。

第 7 轮把漂移定位到「每年重新拟合那一步」，但没有打开它：历史分数缓存
（``outputs/market/top_diagnosis/scores/``）只有 ``date/symbol/score/target``，
任何一年的模型权重都没保存过，所以「同输入 → 不同输出」无法分解。

本轮两个先后依赖的检验，零预算、不调参、不改指纹模块：

``Q1  可复现吗``
    按当年的生产口径重拟合一次，与当年缓存分数做逐日秩相关。
    > 0.99 视为可复现；否则漂移里含不可复现成分，方向应转向 refit 稳定性。

``Q2  同输入 → 不同输出``
    保存 2022–2026 每年的 refit 模型，用**同一批 2024 输入**分别打分，
    外加生产固定模型（``a6e13ad60babda20091e/h5``，训练止于 2025-09-29）作对照。
    六个模型若偏好不同 → 漂移在权重层面，再读树结构；
    六个模型若偏好相同 → 漂移只能来自训练样本分布。

为什么 Q1 用「整年单折」而不是季度循环
--------------------------------------
分数缓存的生成路径是 ``top_decile_diagnosis.load_predictions`` →
``market_regime_replay.run_window``。``run_window`` 是**单折**：训练一切早于
评估段首日的数据，然后给「整年」打分（docstring 里的 one fold, not five）。
``market_training.train_horizon`` 才是按季度循环 refit 的那条路径，产出的是
``evaluation_predictions.parquet``，不是本轮的分数缓存。
用季度循环去对齐逐年缓存，等于拿两种口径互相比，秩相关必然偏低——那不是
「不可复现」，是比错了对象。所以 Q1 逐字复刻 ``run_window`` 的训练与打分。

为什么复现要和生产用同一组超参
------------------------------
``run_window`` 直接用 ``engine`` 里的 ``BASE``（``n_estimators=1000``、
``lgb.early_stopping(40)``），而 ``model.fit_model`` 的 ``_new_model`` 默认
``n_estimators=500``。今年五个窗口的 ``best_iteration`` 都没到 500，
两者实测同解，但 Q1 问的是「同一口径能否重放」，这里直接 import 生产那份
``BASE``，不给自己留解释空间。

为什么不用 ``prepare_samples``
------------------------------
它会往共享的 ``data/market/features/`` 写特征缓存。2022 窗口从 2017-06-09 起，
当年约 4,900 只证券，一次就是数千个新文件、几 GB。本轮只诊断，不该改共享数据，
所以这里复刻它读数据的那几行（行情分区 → ``build_features`` / ``build_labels``），
结果只落 ``_tmp/refit_forensics/``。

已验证重建口径：随机抽 30 个共享缓存文件，按同一份 ``bars`` 独立重算 15 个特征
再逐日对齐，30/30 通过、NaN 失配 0、31,395 个重叠行上 maxdiff 5.6e-06
（中位数 3.4e-07，最大偏差集中在 ``volume_change_5`` / ``volume_ratio_20``
这两个比值型特征）。这是 float32 计算顺序差异带来的累加误差，**不是逐位相同**，
但比特征自身量级小 6～7 个数量级，数值等价。复现脚本：
``_tmp/refit_forensics/verify_feature_cache.py``。

``data/market/features/`` 的 2022–2025 vintage 严重缺证券：vintage 文件数
2,352 / 2,770 / 3,136 / 3,335，而同年从 ``bars`` 重建的证券数是
4,869 / 5,108 / 5,149 / 5,185（缺 36%–52%）。所以历史训练块一律
从 ``data/market/bars`` 重建；2026 窗口的行数与 regime_replay 记录逐位相同。

不修改任何指纹模块
------------------
``model.py`` / ``features.py`` / ``execution.py`` / ``research.py`` /
``conditions.py`` / ``config.toml`` 都没动。保存模型用的是 ``fit_model`` 的
公开返回值，放在本脚本里，生产训练路径一个字节都没变。

用法
----
    PYTHONPATH=src .venv/Scripts/python.exe scripts/refit_forensics.py --stage reproduce
    PYTHONPATH=src .venv/Scripts/python.exe scripts/refit_forensics.py --stage transfer
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from quant_stock.data import PROJECT_ROOT
from quant_stock.features import FEATURES, build_features, build_labels
from quant_stock.market_training import DEFAULT_SETTINGS, calendar, split_before
from quant_stock.model import fit_model, predict_scores

ROOT = Path(PROJECT_ROOT)
OUT = ROOT / "outputs" / "market" / "refit_forensics"
TMP = ROOT / "_tmp" / "refit_forensics"
SCORES = ROOT / "outputs" / "market" / "top_diagnosis" / "scores"
PRODUCTION_RUN = "a6e13ad60babda20091e"
FIXED_MODEL = ROOT / "outputs/market/training/runs" / PRODUCTION_RUN / "h5/model.joblib"

VOL_COLUMN = "volatility_20"
RANGE_COLUMN = "range_pct"
SPLIT_COLUMNS = ("volatility_20", "downside_volatility_20", "range_pct")
HORIZON = 5


def _replay_base() -> dict:
    """生产 ``run_window`` 用的那份超参，直接 import，避免抄错。"""
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from market_regime_replay import BASE  # noqa: WPS433 — 只为对齐口径

    return dict(BASE)


def normalise(series: pd.Series) -> pd.Series:
    """统一成 6 位代码。

    分数缓存自己就不一致：2022 那份是 ``SSE:600000``，2023–2026 四份是裸
    ``600000``（写出时的版本不同）。面板侧一律是 ``EXCHANGE:CODE``。上一版
    只在面板侧归一化、缓存侧只做了 ``astype(str)``，2023 年起 merge 直接 0 行。
    """
    return series.astype(str).str.split(":").str[-1].str.zfill(6)


# ---------------------------------------------------------------------------
# 面板：按 refit 窗口重建，只写 _tmp
# ---------------------------------------------------------------------------

def window_bounds(root: Path, through: pd.Timestamp, settings: dict) -> tuple[pd.Timestamp, pd.Timestamp, pd.DatetimeIndex]:
    """``prepare_samples`` 的窗口口径：评估段是最后 4 个季度，训练回看 1008+ 日。"""
    dates = calendar(root, through)
    eval_start = (dates[-1].to_period("Q") - settings["evaluation_quarters"]).start_time
    prior = dates[dates < eval_start]
    lookback = (settings["train_sessions"] + settings["valid_sessions"] + 60
                + 2 * max(settings["horizons"]) + 5)
    first = prior[max(0, len(prior) - lookback)] if len(prior) else dates[0]
    return first, dates[-1], dates


def build_window(root: Path, through: pd.Timestamp, settings: dict,
                 cache_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """复刻 ``prepare_samples`` 的数据读取，只保留一个窗口需要的日期。"""
    cache_dir = cache_dir or TMP
    # 缓存 key 用窗口最后一个交易日：同一年可能被两种 through 调用（缓存文件的
    # 日期最大值、当年 12-31），用 as_of 当 key 才能命中同一份面板。
    _, as_of, _ = window_bounds(root, through, settings)
    cache = cache_dir / f"window_{as_of.date()}.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
        frame["date"] = pd.to_datetime(frame["date"])
        # 窗口缓存带着 ``*_h`` 后缀的标签列，没有裸的 ``label_end_date``：
        # 上一版在这里无条件取 ``frame["label_end_date"]``，2022 年一命中缓存
        # 就抛 KeyError。（分数缓存只有 date/symbol/score/target 四列。）
        frame["symbol"] = frame.symbol.astype(str).astype("category")
        return frame, calendar(root, through)

    first, as_of, dates = window_bounds(root, through, settings)
    window = dates[dates >= first]
    coverage = json.loads((root / "outputs/market/coverage.json").read_text(encoding="utf-8"))
    securities = pd.read_csv(root / "data/market/securities.csv", dtype=str).fillna("")
    metadata = securities.set_index("security_id").to_dict("index")

    prepared = []
    for entry in coverage["securities"]:
        sid = str(entry.get("security_id", ""))
        if sid not in metadata or not entry.get("path"):
            continue
        path = Path(entry["path"])
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            continue
        bars = pd.read_parquet(path, filters=[("date", ">=", first), ("date", "<=", as_of)])
        if bars.empty:
            continue
        bars["date"] = pd.to_datetime(bars["date"])
        listed = pd.to_datetime(metadata[sid].get("ipo_date", metadata[sid].get("list_date")),
                                errors="coerce")
        retired = pd.to_datetime(metadata[sid].get("out_date", metadata[sid].get("delist_date")),
                                 errors="coerce")
        if pd.notna(listed):
            bars = bars.loc[bars["date"] >= listed]
        if pd.notna(retired):
            bars = bars.loc[bars["date"] < retired]
        if bars.empty:
            continue
        bars["symbol"] = sid
        bars.attrs["market_calendar"] = window
        ready = build_features(bars)[["date", "symbol", *FEATURES]].copy()
        for horizon in settings["horizons"]:
            labels = build_labels(bars, horizon).drop(columns=["target", "horizon"])
            labels = labels.rename(columns={name: f"{name}_{horizon}" for name in
                                            ("next_return", "label_start_date", "label_end_date")})
            ready = ready.merge(labels, on=["date", "symbol"], how="left", validate="one_to_one")
        if ready.empty:
            continue
        for column in FEATURES + [f"next_return_{h}" for h in settings["horizons"]]:
            ready[column] = ready[column].astype("float32")
        prepared.append(ready)
        del bars
    if not prepared:
        raise ValueError("没有符合上市区间要求的证券")
    data = pd.concat(prepared, ignore_index=True)
    del prepared
    gc.collect()
    data = data.sort_values(["date", "symbol"]).reset_index(drop=True)
    data["symbol"] = data.symbol.astype("category")
    for horizon in settings["horizons"]:
        column = f"next_return_{horizon}"
        data[f"target_{horizon}"] = (data[column]
                                     - data.groupby("date")[column].transform("mean")).astype("float32")
    cache.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(cache, index=False)
    return data, dates


def horizon_frame(data: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """``market_training.horizon_frame`` 的等价物，容忍两种面板来源。

    窗口缓存（本脚本建的）带 ``label_end_date_5`` 等带后缀的列；``panel_*.parquet``
    （上一版按 vintage 拼的）只有裸 ``label_end_date`` + ``target``。两条路都要能出
    同一张表，否则命不命中缓存会改变结果。
    """
    names = ["next_return", "label_start_date", "label_end_date", "target"]
    suffixed = f"label_end_date_{horizon}"
    if suffixed in data.columns:
        columns = ["date", "symbol", *FEATURES, *[f"{name}_{horizon}" for name in names]]
        frame = data[[c for c in columns if c in data.columns]].copy()
        frame = frame.rename(columns={f"{name}_{horizon}": name for name in names
                                      if f"{name}_{horizon}" in frame.columns})
    elif "label_end_date" in data.columns:
        columns = ["date", "symbol", *FEATURES, *names]
        frame = data[[c for c in columns if c in data.columns]].copy()
    else:
        raise KeyError("面板既没有 label_end_date_5 也没有 label_end_date")
    for name in ("label_start_date", "label_end_date"):
        if name in frame.columns:
            frame[name] = pd.to_datetime(frame[name])
    if "target" not in frame.columns:
        raise KeyError("面板缺少 target")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["symbol"] = normalise(frame["symbol"])
    frame["horizon"] = horizon
    return frame


def window_frame(through: pd.Timestamp, settings: dict) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    data, dates = build_window(ROOT, through, settings)
    frame = horizon_frame(data)
    return frame, dates


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------

def daily_top_profile(day: pd.DataFrame, score_col: str = "score", quantile: float = 0.9) -> dict | None:
    usable = day.dropna(subset=[score_col, VOL_COLUMN, RANGE_COLUMN])
    if len(usable) < 100:
        return None
    top = usable[score_col] >= usable[score_col].quantile(quantile)
    if not top.any():
        return None
    return {"vol_pct": float(usable[VOL_COLUMN].rank(pct=True)[top].mean()),
            "range_pct": float(usable[RANGE_COLUMN].rank(pct=True)[top].mean()),
            "market_vol_median": float(usable[VOL_COLUMN].median()),
            "picked_vol_median": float(usable.loc[top, VOL_COLUMN].median()),
            "n": int(len(usable))}


def profile(frame: pd.DataFrame, score_col: str = "score") -> dict:
    rows = [daily_top_profile(day, score_col) for _, day in frame.groupby("date", observed=True)]
    table = pd.DataFrame([r for r in rows if r])
    if table.empty:
        return {}
    out = {"sessions": int(len(table))}
    for column in ("vol_pct", "range_pct", "market_vol_median", "picked_vol_median"):
        series = table[column].astype(float).dropna()
        se = series.std(ddof=1) / np.sqrt(len(series)) if len(series) > 1 else float("nan")
        out[column] = {"mean": float(series.mean()), "se": float(se),
                       "t": float(series.mean() / se) if se and se > 0 else float("nan")}
    return out


def rank_agreement(left: pd.DataFrame, right: pd.DataFrame) -> dict:
    merged = left.merge(right, on=["date", "symbol"], suffixes=("_a", "_b"))
    if merged.empty:
        return {"rows": 0, "sessions": 0}
    values = []
    for _, day in merged.groupby("date", observed=True):
        if len(day) < 50 or day["score_a"].nunique() < 3 or day["score_b"].nunique() < 3:
            continue
        values.append(day["score_a"].corr(day["score_b"], method="spearman"))
    series = pd.Series(values, dtype="float64").dropna()
    diff = (merged["score_a"] - merged["score_b"]).abs()
    return {"rows": int(len(merged)), "sessions": int(len(series)),
            "mean_rank_corr": float(series.mean()) if len(series) else float("nan"),
            "min_rank_corr": float(series.min()) if len(series) else float("nan"),
            "share_sessions_above_099": float((series > 0.99).mean()) if len(series) else float("nan"),
            "exact_equal_share": float((merged["score_a"] == merged["score_b"]).mean()),
            "max_abs_diff": float(diff.max())}


def agreement_daily(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    merged = left.merge(right, on=["date", "symbol"], suffixes=("_a", "_b"))
    rows = []
    for date, day in merged.groupby("date", observed=True):
        if len(day) < 50 or day["score_a"].nunique() < 3 or day["score_b"].nunique() < 3:
            continue
        rows.append({"date": pd.Timestamp(date).date(), "names": int(len(day)),
                     "rank_corr": float(day["score_a"].corr(day["score_b"], method="spearman"))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 树结构
# ---------------------------------------------------------------------------

def split_census(estimator, feature_names: list[str]) -> dict:
    """每一列被用作分裂特征的次数，按「分裂次数」和「增益」两种口径。"""
    booster = estimator.booster_ if hasattr(estimator, "booster_") else estimator
    dump = booster.dump_model()
    counts = dict.fromkeys(feature_names, 0)
    gains = dict.fromkeys(feature_names, 0.0)
    total_nodes = 0
    total_gain = 0.0

    def walk(node):
        nonlocal total_nodes, total_gain
        if "split_feature" in node:
            name = node.get("split_feature_name") or feature_names[int(node["split_feature"])]
            counts[name] = counts.get(name, 0) + 1
            gain = float(node.get("split_gain", 0.0))
            gains[name] = gains.get(name, 0.0) + gain
            total_nodes += 1
            total_gain += gain
            for key in ("left_child", "right_child"):
                if key in node:
                    walk(node[key])

    for tree in dump.get("tree_info", []):
        walk(tree["tree_structure"])
    return {
        "trees": len(dump.get("tree_info", [])),
        "split_nodes": total_nodes,
        "count_share": {k: (v / total_nodes if total_nodes else 0.0) for k, v in counts.items()},
        "gain_share": {k: (v / total_gain if total_gain else 0.0) for k, v in gains.items()},
        "volatility_family_share": {
            "count": sum(counts.get(k, 0) for k in SPLIT_COLUMNS) / total_nodes if total_nodes else 0.0,
            "gain": sum(gains.get(k, 0.0) for k in SPLIT_COLUMNS) / total_gain if total_gain else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# 阶段 1：复现（生产 run_window 口径：整年单折）
# ---------------------------------------------------------------------------

def cached_windows() -> dict[int, dict]:
    """把分数缓存与 regime_replay 记录对上，拿到当年真正的 ``through``。"""
    replay_path = ROOT / "outputs/market/regime_replay/regime_replay.json"
    replay = json.loads(replay_path.read_text(encoding="utf-8")) if replay_path.exists() else {}
    by_end = {row["eval_end"]: row for row in replay.get("windows", [])}
    found = {}
    for path in sorted(SCORES.glob("20*.parquet")):
        stem = path.stem  # ``2022-01-01_2022-12-30``
        start, end = stem.split("_")
        year = int(start[:4])
        found[year] = {"path": path, "eval_start": start, "eval_end": end,
                       "replay": by_end.get(end)}
    return found


def fit_replay_model(frame: pd.DataFrame, dates: pd.DatetimeIndex, boundary: pd.Timestamp,
                     settings: dict, base: dict, patience: int = 40):
    """``market_regime_replay.run_window`` 的训练部分，逐行对齐。"""
    import lightgbm as lgb

    training, validation = split_before(frame, dates, boundary, settings)
    training = training.dropna(subset=[*FEATURES, "target"])
    validation = validation.dropna(subset=[*FEATURES, "target"])
    if training.empty or validation.empty:
        raise ValueError("训练或验证集为空")
    estimator = lgb.LGBMRegressor(**base)
    started = time.time()
    estimator.fit(training[FEATURES], training["target"],
                  eval_X=validation[FEATURES], eval_y=validation["target"],
                  callbacks=[lgb.early_stopping(patience, verbose=False)])
    trees = int(estimator.best_iteration_ or estimator.n_estimators)
    info = {"trees": trees, "train_rows": int(len(training)),
            "valid_rows": int(len(validation)),
            "train_sessions": int(training["date"].nunique()),
            "valid_sessions": int(validation["date"].nunique()),
            "train_start": str(training["date"].min().date()),
            "train_end": str(training["date"].max().date()),
            "train_label_max": str(pd.to_datetime(training["label_end_date"]).max().date()),
            "valid_start": str(validation["date"].min().date()),
            "fit_s": round(time.time() - started, 1)}
    return estimator, info


def stage_reproduce(settings: dict, years: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)) -> dict:
    base = _replay_base()
    report = {"stage": "reproduce",
              "method": ("逐字复刻 market_regime_replay.run_window：评估段 = 当年整年，"
                         "训练一切早于评估段首日的数据，split_before 756/252，"
                         "超参取 run_window 的 BASE（n_estimators=1000, early_stopping(40)）。"
                         "分数缓存由 top_decile_diagnosis.load_predictions 调 run_window 生成。"),
              "windows": [], "cache_provenance": {}, "note": ""}
    cached = cached_windows()
    for year in years:
        window = {"year": year}
        entry = cached.get(year)
        if entry is None:
            window["status"] = "missing"
            window["reason"] = f"{SCORES} 下没有 {year} 年的分数缓存，无法比对"
            report["windows"].append(window)
            print(f"[reproduce] {year}: 缓存缺失，跳过并记录", flush=True)
            continue
        path = entry["path"]
        frame_cache = pd.read_parquet(path)
        frame_cache["date"] = pd.to_datetime(frame_cache["date"])
        frame_cache["symbol"] = normalise(frame_cache["symbol"])
        window.update({
            "cache_file": path.name,
            "cache_rows": int(len(frame_cache)),
            "cache_sessions": int(frame_cache.date.nunique()),
            "cache_median_names": float(frame_cache.groupby("date").size().median()),
            "cache_symbols": int(frame_cache.symbol.nunique()),
            "cache_first_date": str(frame_cache.date.min().date()),
            "cache_last_date": str(frame_cache.date.max().date()),
        })
        if entry["replay"]:
            window["replay_record"] = {
                key: entry["replay"].get(key) for key in
                ("eval_start", "eval_end", "train_sessions", "validation_sessions",
                 "eval_sessions", "train_rows", "trees", "rank_ic")}
        report["cache_provenance"][year] = {
            "score_cache": str(path.relative_to(ROOT)),
            "generator": "scripts/top_decile_diagnosis.py:load_predictions -> "
                         "scripts/market_regime_replay.py:run_window",
            "split": "split_before(train_sessions=756, valid_sessions=252)",
            "replay_window": entry["replay"].get("eval_start") if entry["replay"] else None,
        }
        started = time.time()
        try:
            through = pd.Timestamp(entry["eval_end"])
            frame, dates = window_frame(through, settings)
            eval_start = pd.Timestamp(f"{year}-01-01")
            evaluation = frame.loc[frame.date.between(eval_start, through)
                                   & (frame.label_end_date <= through)].dropna(subset=["target"])
            if evaluation.empty:
                raise ValueError(f"{eval_start.date()}–{through.date()} 没有可评估样本")
            boundary = evaluation.date.min()
            model, fit_info = fit_replay_model(frame, dates, boundary, settings, base)
            scored = evaluation.dropna(subset=FEATURES).copy()
            scored["score"] = model.predict(scored[FEATURES])
            scored = scored[["date", "symbol", "score"]].copy()
            scored["symbol"] = normalise(scored["symbol"])

            window["status"] = "ok"
            window["boundary"] = str(pd.Timestamp(boundary).date())
            window["eval_end"] = str(through.date())
            window["fit"] = fit_info
            window["reproduced_rows"] = int(len(scored))
            window["reproduced_sessions"] = int(scored.date.nunique())
            window["agreement"] = rank_agreement(frame_cache[["date", "symbol", "score"]], scored)
            daily = agreement_daily(frame_cache[["date", "symbol", "score"]], scored)
            window["daily_rank_corr"] = {
                "mean": float(daily.rank_corr.mean()) if len(daily) else float("nan"),
                "median": float(daily.rank_corr.median()) if len(daily) else float("nan"),
                "min": float(daily.rank_corr.min()) if len(daily) else float("nan"),
                "max": float(daily.rank_corr.max()) if len(daily) else float("nan"),
                "sessions": int(len(daily)),
                "share_above_099": float((daily.rank_corr > 0.99).mean()) if len(daily) else float("nan"),
                "share_above_095": float((daily.rank_corr > 0.95).mean()) if len(daily) else float("nan"),
            }
            window["daily_rank_corr_series"] = daily.to_dict("records")
            # 口径旁证：重放出来的分数，也应该重放出第 7 轮的 vol_pct
            merged = scored.merge(frame[["date", "symbol", VOL_COLUMN, RANGE_COLUMN]],
                                  on=["date", "symbol"], how="inner")
            window["reproduced_profile"] = profile(merged)
            cached_profile = frame_cache.merge(
                frame[["date", "symbol", VOL_COLUMN, RANGE_COLUMN]], on=["date", "symbol"], how="inner")
            window["cached_profile"] = profile(cached_profile)
            # 样本同一性：两边 target 的差就是「面板是否同一批样本」的硬检验。
            # 注意 frame 的 target 是 float32 的原口径，缓存那份只有 target；
            # 用 merge 后缀而不是 **suffixes 重复传，避免 pandas 报重复关键字。
            both = frame_cache.loc[:, ["date", "symbol", "target"]].merge(
                frame.loc[:, ["date", "symbol", "target"]],
                on=["date", "symbol"], suffixes=("_cache", "_panel"))
            if len(both):
                diff = (both["target_cache"] - both["target_panel"]).abs()
                window["target_check"] = {"rows": int(len(both)),
                                          "max_abs_diff": float(diff.max()),
                                          "share_equal": float((diff < 1e-6).mean())}
            window["elapsed_s"] = round(time.time() - started, 1)
            agreement = window.get("agreement") or {}
            corr = agreement.get("mean_rank_corr")
            corr_text = f"{corr:.6f}" if corr is not None and corr == corr else "nan"
            print(f"[reproduce] {year}: rank_corr={corr_text} "
                  f"sessions={agreement.get('sessions')} "
                  f"exact={agreement.get('exact_equal_share', float('nan')):.4f} "
                  f"trees={fit_info['trees']} ({window['elapsed_s']}s) "
                  f"merged_rows={agreement.get('rows')}", flush=True)
        except Exception as error:
            window["status"] = "error"
            window["error"] = f"{type(error).__name__}: {error}"
            print(f"[reproduce] {year}: {window['error']}", flush=True)
        report["windows"].append(window)
        frame = None
        del frame_cache
        gc.collect()
        gc.collect()
    ok = [w for w in report["windows"] if w.get("status") == "ok"]
    if len(ok) < len(years):
        report["note"] = "有年份未跑通或缓存缺失，见各 window 的 status/reason"
    return report


# ---------------------------------------------------------------------------
# 阶段 2：同输入 → 不同输出
# ---------------------------------------------------------------------------

def fit_year_model(year: int, settings: dict) -> tuple[object, dict, pd.DataFrame]:
    """拟合「第 year 年的 refit」：训练到 year-01-01 之前，验证段紧随其后。

    与生产季度循环的**首个 fold** 同口径（``split_before``，756/252）：
    2023 年的 refit 就是 2023Q1 折，2024 年是 2024Q1 折，依此类推。
    """
    through = pd.Timestamp(f"{year}-12-31")
    if year >= 2026:  # 2026 窗口只到数据最新一天
        through = pd.Timestamp("2026-10-29")
    frame, dates = window_frame(through, settings)
    boundary = pd.Timestamp(f"{year}-01-01")
    training, validation = split_before(frame, dates, boundary, settings)
    training = training.dropna(subset=[*FEATURES, "target"])
    validation = validation.dropna(subset=[*FEATURES, "target"])
    started = time.time()
    model = fit_model(training, validation, params=settings["params"], horizon=HORIZON)
    info = {"year": year, "boundary": str(boundary.date()),
            "train_rows": int(len(training)), "valid_rows": int(len(validation)),
            "train_sessions": int(training["date"].nunique()),
            "valid_sessions": int(validation["date"].nunique()),
            "train_start": str(training["date"].min().date()),
            "train_end": str(training["date"].max().date()),
            "train_label_max": str(pd.to_datetime(training["label_end_date"]).max().date()),
            "valid_start": str(validation["date"].min().date()),
            "trees": int(model.best_iteration or 0), "version": model.version,
            "fit_s": round(time.time() - started, 1)}
    return model, info, frame


def common_input(settings: dict, year: int = 2024, sessions: int = 120) -> pd.DataFrame:
    """六个模型共用的那一批输入，落盘一次，之后只读。"""
    cache = TMP / f"common_{year}_{sessions}.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
        frame["date"] = pd.to_datetime(frame["date"])
        frame["symbol"] = normalise(frame["symbol"])
        return frame
    frame, _ = window_frame(pd.Timestamp(f"{year}-12-31"), settings)
    sample = frame.loc[(frame.date.dt.year == year) & frame.target.notna()].dropna(subset=FEATURES)
    # 均匀抽满 ``sessions`` 天，不是固定步长：2024 只有 236 个合格交易日，
    # 步长 2 恰好漏掉中间两天，只拿到 118 天。宁可稀疏一点，也要凑够 120。
    all_days = np.array(sorted(sample.date.unique()))
    picked = np.unique(np.linspace(0, len(all_days) - 1, min(sessions, len(all_days))).round().astype(int))
    days = all_days[picked]
    # ``volatility_20`` / ``range_pct`` 本身就在 ``FEATURES`` 里，别再追加一遍，
    # 否则 parquet 写出时报 Duplicate column names。
    keep = ["date", "symbol", *FEATURES, *[c for c in (VOL_COLUMN, RANGE_COLUMN) if c not in FEATURES]]
    sample = sample.loc[sample.date.isin(days), keep]
    sample = sample.copy()
    sample["symbol"] = normalise(sample["symbol"])
    sample.to_parquet(cache, index=False)
    return sample


def fixed_model_info(common: pd.DataFrame) -> dict:
    import joblib

    import lightgbm as lgb  # noqa: F401 — joblib 反序列化需要

    fitted = joblib.load(FIXED_MODEL)
    scored = predict_scores(fitted, common)[["date", "symbol", "score"]]
    scored["symbol"] = normalise(scored["symbol"])
    merged = scored.merge(common[["date", "symbol", VOL_COLUMN, RANGE_COLUMN]],
                          on=["date", "symbol"], how="inner")
    result_path = FIXED_MODEL.parent / "result.json"
    scope = {}
    if result_path.exists():
        scope = json.loads(result_path.read_text(encoding="utf-8")).get("fitted_scope", {})
    info = {"label": "fixed_2025_09", "trained_until": fitted.trained_until,
            "validation_until": fitted.validation_until,
            "trees": int(fitted.best_iteration or 0),
            "train_rows": int(scope.get("train_rows", 0)),
            "train_start": scope.get("train_start"),
            "valid_start": scope.get("valid_start"),
            "fit_s": None,
            "model_path": str(FIXED_MODEL.relative_to(ROOT)),
            "profile": profile(merged)}
    census = split_census(fitted.estimator, FEATURES)
    return info, scored, census


def _model_info(year: int, model) -> dict:
    """从已保存的 ``FittedModel`` 还原 ``fit_year_model`` 产出的那组字段。

    ``fit_year_model`` 用 ``split_before(..., year-01-01, settings)``，与 Q1 复现
    的**同一年**完全同一个边界和同一套 756/252，所以检查点缺失时，训练规模可以
    从同年的复现记录里取，口径一致（不是估的）。两者都没有就标 None。
    """
    info = {"year": year, "boundary": f"{year}-01-01",
            "trees": int(model.best_iteration or 0), "version": model.version,
            "trained_until": model.trained_until,
            "validation_until": model.validation_until,
            "fit_s": None, "source": "joblib-reuse"}
    fields = ("train_rows", "valid_rows", "train_sessions", "valid_sessions",
              "train_start", "train_end", "train_label_max", "valid_start", "fit_s")
    checkpoint = TMP / f"transfer_refit_{year}.json"
    if checkpoint.exists():
        cached = json.loads(checkpoint.read_text(encoding="utf-8")).get("model", {})
        for name in fields:
            if name in cached:
                info[name] = cached[name]
        info["source"] = "checkpoint"
        return info
    report_path = OUT / "refit_forensics.json"
    if report_path.exists():
        windows = json.loads(report_path.read_text(encoding="utf-8")).get("reproduce", {}).get("windows", [])
        for window in windows:
            if window.get("year") == year and window.get("fit"):
                for name in fields:
                    if name in window["fit"]:
                        info[name] = window["fit"][name]
                info["source"] = "reproduce-record"
                break
    return info


def _checkpoint(directory: Path, key: str, info: dict, census: dict) -> None:
    """每完成一个模型就写一份小文件，作为内存不足时的兜底。"""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"transfer_{key}.json"
    path.write_text(json.dumps({"model": info, "split_census": census}, ensure_ascii=False,
                               indent=1, default=str), encoding="utf-8")


def stage_transfer(settings: dict, common_year: int = 2024, sessions: int = 120,
                   reuse_models: bool = False) -> dict:
    """五个年度 refit 模型 + 生产固定模型 × 同一批 common_year 输入。

    ``reuse_models`` 直接加载 ``_tmp/refit_forensics/model_<year>.joblib`` 打分，
    不再拟合。诊断口径不变（同一批输入、同一套指标），只是省掉重复训练；
    上一轮已经把这五个模型拟合好并在同口径下验过，结果可复用。
    """
    common = common_input(settings, common_year, sessions)
    report = {"stage": "transfer", "common_year": common_year,
              "models_reused": bool(reuse_models),
              "common_rows": int(len(common)),
              "common_sessions": int(common.date.nunique()),
              "common_first_date": str(common.date.min().date()),
              "common_last_date": str(common.date.max().date()),
              "common_median_names": float(common.groupby("date").size().median()),
              "models": {}, "matrix": {}, "split_census": {},
              "note": ""}

    scores: dict[str, pd.DataFrame] = {}

    info, scored, census = fixed_model_info(common)
    info["preference"] = preference_profile(scored, common)
    report["models"]["fixed_2025_09"] = info
    report["split_census"]["fixed_2025_09"] = census
    scores["fixed_2025_09"] = scored
    _checkpoint(TMP, "fixed_2025_09", info, census)
    print(f"[transfer] fixed_2025_09 trees={info['trees']} "
          f"vol_pct={info['profile'].get('vol_pct', {}).get('mean'):.4f}", flush=True)

    for year in (2022, 2023, 2024, 2025, 2026):
        key = f"refit_{year}"
        model_path = TMP / f"model_{year}.joblib"
        try:
            if reuse_models:
                import joblib

                model = joblib.load(model_path)
                info = _model_info(year, model)
            else:
                model, info, _frame = fit_year_model(year, settings)
                import joblib

                joblib.dump(model, model_path)
        except Exception as error:
            report["models"][key] = {"error": f"{type(error).__name__}: {error}"}
            print(f"[transfer] {key} fit failed: {error}", flush=True)
            continue
        scored = predict_scores(model, common)[["date", "symbol", "score"]]
        scored["symbol"] = normalise(scored["symbol"])
        merged = scored.merge(common[["date", "symbol", VOL_COLUMN, RANGE_COLUMN]],
                              on=["date", "symbol"], how="inner")
        info["label"] = key
        info["profile"] = profile(merged)
        info["preference"] = preference_profile(scored, common)
        info["model_path"] = str(model_path.relative_to(ROOT))
        census = split_census(model.estimator, FEATURES)
        report["models"][key] = info
        report["split_census"][key] = census
        scores[key] = scored
        # 每个模型跑完立刻落盘：整套六个模型都在内存里时再序列化会 MemoryError，
        # 失败又是静默的（旧文件保持原样），看起来像「跑完但结果没更新」。
        _checkpoint(TMP, key, info, census)
        print(f"[transfer] {key} trees={info['trees']} train_rows={info['train_rows']} "
              f"vol_pct={info['profile'].get('vol_pct', {}).get('mean'):.4f} "
              f"range_pct={info['profile'].get('range_pct', {}).get('mean'):.4f}", flush=True)
        _frame = None
        del merged, model
        gc.collect()
        gc.collect()

    keys = ["fixed_2025_09", *[f"refit_{y}" for y in (2022, 2023, 2024, 2025, 2026)]]
    keys = [k for k in keys if k in scores]
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            report["matrix"][f"{left}_vs_{right}"] = rank_agreement(scores[left], scores[right])

    # 汇总：六个模型在同一批输入上的波动率偏好跨度
    vol = {k: report["models"][k].get("profile", {}).get("vol_pct", {}).get("mean")
           for k in keys if "profile" in report["models"][k]}
    rng = {k: report["models"][k].get("profile", {}).get("range_pct", {}).get("mean")
           for k in keys if "profile" in report["models"][k]}
    vol_values = [v for v in vol.values() if v == v]
    rng_values = [v for v in rng.values() if v == v]
    refits = [v for k, v in vol.items() if k.startswith("refit_") and v == v]
    report["summary"] = {
        "vol_pct": vol, "range_pct": rng,
        "vol_pct_span_all": float(max(vol_values) - min(vol_values)) if vol_values else None,
        "vol_pct_span_refits": float(max(refits) - min(refits)) if refits else None,
        "vol_pct_fixed": vol.get("fixed_2025_09"),
        "fixed_minus_refit_min": (float(vol["fixed_2025_09"] - min(refits))
                                  if refits and vol.get("fixed_2025_09") == vol.get("fixed_2025_09") else None),
        "fixed_minus_refit_max": (float(vol["fixed_2025_09"] - max(refits))
                                  if refits and vol.get("fixed_2025_09") == vol.get("fixed_2025_09") else None),
        "range_pct_span_refits": float(max(rng_values) - min(rng_values)) if rng_values else None,
        "ranking_by_vol_pct": [k for k, _ in sorted(vol.items(), key=lambda kv: kv[1])],
        "refit_2024_rank": ([k for k, _ in sorted(vol.items(), key=lambda kv: kv[1])].index("refit_2024") + 1
                            if "refit_2024" in vol else None),
    }
    # 偏好强度 vs 观测 vol_pct：单列 volatility_20 到底解释了多少？
    # 这是本轮最容易被过度解读的一步，所以把相关系数算出来写进报告，而不是肉眼读表。
    strength = {k: report["models"][k].get("preference", {}).get("volatility_20", {}).get("mean")
                for k in keys if "preference" in report["models"][k]}
    pairs = [(strength[k], vol[k]) for k in keys
             if k in strength and k in vol and strength[k] == strength[k] and vol[k] == vol[k]]
    if len(pairs) >= 3:
        left = pd.Series([p[0] for p in pairs])
        right = pd.Series([p[1] for p in pairs])
        report["summary"]["strength_vs_vol_pct"] = {
            "metric": "preference['volatility_20']['mean'] vs profile['vol_pct']['mean']",
            "spearman": float(left.corr(right, method="spearman")),
            "pearson": float(left.corr(right)),
            "models": [k for k in keys if k in strength and k in vol],
            "strength_ranking_weak_to_strong": [k for k, _ in sorted(strength.items(), key=lambda kv: kv[1])],
        }
    return report


def preference_profile(scored: pd.DataFrame, common: pd.DataFrame,
                       feature_names: list[str] = FEATURES) -> dict:
    """分数对每个特征的日横截面秩相关均值 —— 模型「偏好什么」的直接读数。

    树结构的分裂份额说明「用了哪个特征」，但同样份额下方向可以相反。
    这里在同一批输入上直接看分数与各特征的单调关系，能分出
    「更爱波动大的」和「更爱波动小的」是两回事。
    """
    merged = scored.merge(common[["date", "symbol", *feature_names]],
                          on=["date", "symbol"], how="inner")
    if merged.empty:
        return {}
    out = {}
    for name in feature_names:
        values = []
        for _, day in merged.groupby("date", observed=True):
            day = day.dropna(subset=["score", name])
            if len(day) < 100 or day[name].nunique() < 3:
                continue
            values.append(day["score"].corr(day[name], method="spearman"))
        series = pd.Series(values, dtype="float64").dropna()
        if len(series) > 1:
            se = series.std(ddof=1) / np.sqrt(len(series))
            out[name] = {"mean": float(series.mean()), "se": float(se),
                         "t": float(series.mean() / se) if se > 0 else float("nan"),
                         "sessions": int(len(series))}
    return out


def _json_default(value):
    """``daily_rank_corr_series`` 里带 ``datetime.date``，``default=float`` 会炸。"""
    if isinstance(value, (pd.Timestamp,)) or hasattr(value, "isoformat"):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="reproduce",
                        choices=["reproduce", "transfer", "all"])
    parser.add_argument("--years", default="2022,2023,2024,2025,2026",
                        help="reproduce 阶段要做哪几年（逗号分隔）")
    parser.add_argument("--report", default=str(OUT / "refit_forensics.json"))
    parser.add_argument("--reuse-models", action="store_true",
                        help="transfer 直接复用 _tmp 里已保存的年度模型，不重新拟合")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    settings = {**DEFAULT_SETTINGS}
    report = {}
    if args.stage in ("reproduce", "all"):
        report["reproduce"] = stage_reproduce(settings, tuple(int(y) for y in args.years.split(",")))
    if args.stage in ("transfer", "all"):
        report["transfer"] = stage_transfer(settings, reuse_models=args.reuse_models)
    path = Path(args.report)
    # 分阶段先落一份，合并再写主文件：脚本结束时内存正好处在峰值附近
    # （600k 行输入 + 6 个模型的分数还在），直接拼大 JSON 会 MemoryError，
    # 而失败又静默保留旧文件，看起来像「跑成功了结果没变」。
    stage_path = path.with_name(path.name + f".{args.stage}.part")
    stage_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=_json_default),
                          encoding="utf-8")
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing.update(report)
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2, default=_json_default),
                    encoding="utf-8")
    stage_path.unlink(missing_ok=True)
    print(f"[report] {path}", flush=True)


if __name__ == "__main__":
    main()
