"""Why did the model drift from high-volatility to low-volatility picks? (round 7)

Round 6 measured the drift and stopped there. The model's top decile sat at the
0.524 volatility percentile in 2022, 0.648 in 2023, then 0.373 / 0.291 / 0.305 in
2024-2026. That is the one monotone series in the whole diagnosis, and it is the
likely source of round 5's widening breadth gradient: a book of ten quiet names
has no right tail to catch.

The question here is *why*, and the answer has to be falsifiable. Five candidates
were on the table; this script turns them into tests that can fail.

The decomposition
-----------------
Two things can make the model's picks quieter: the market can change (the same
rule selects quieter names because the names themselves moved), or the model can
change (a different training window produces a different mapping from features to
score). Those are separable without training anything new, because the yearly
score caches come from *different* walk-forward models, and the saved production
model is a *fixed* mapping that can be applied to every year.

  A. Model-side: apply the fixed 2025-09-trained model to each year's
     cross-section. If the picks' volatility percentile still falls, the drift is
     in the inputs, not the model.
  B. Market-side: hold the rule fixed instead of the weights -- rank each day's
     cross-section by a fixed linear score in the fifteen features and watch the
     picks' volatility percentile. If that also falls, the market moved.
  C. Feature-side: exact tree SHAP on the fixed model, per year. Decomposes the
     score into per-feature contributions and asks which feature's contribution
     to *being picked* drifted. Distinguishes "the same feature means something
     else now" from "a different feature drives the pick now".
  D. Label-side: the target is demeaned cross-sectionally each day. If the
     cross-sectional dispersion of forward returns changed, the same absolute
     edge maps to a different target, and an L2 objective re-weights the sample
     differently.

Every test reports a counterfactual as well as the observed number, because a
drift that survives both "hold the model fixed" and "hold the market fixed" is
the only kind that is really about the model.

Nothing here trains a model, writes an experiment-ledger entry, or touches a
fingerprint module. Zero budget.

Output:
    outputs/market/vol_drift/vol_drift.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_stock.features import FEATURES  # noqa: E402

SCORES = ROOT / "outputs" / "market" / "top_diagnosis" / "scores"
RUNS = ROOT / "outputs" / "market" / "training" / "runs"
OUT = ROOT / "outputs" / "market" / "vol_drift"
TMP = ROOT / "_tmp" / "vol_drift"

YEARS = (2022, 2023, 2024, 2025, 2026)
#: The production model whose scores are on disk, and the only saved model that
#: was trained on data the later years did not see. Used as the fixed mapping.
FIXED_RUN = "a6e13ad60babda20091e"
FIXED_HORIZON = 5


def normalise(series: pd.Series) -> pd.Series:
    return series.astype(str).str.split(":").str[-1].str.zfill(6)


def load_scores() -> pd.DataFrame:
    frames = []
    for path in sorted(SCORES.glob("*.parquet")):
        frame = pd.read_parquet(path)
        frame["date"] = pd.to_datetime(frame["date"])
        frame["symbol"] = normalise(frame["symbol"])
        frames.append(frame)
    if not frames:
        raise RuntimeError(f"没有分数缓存：{SCORES}")
    scores = pd.concat(frames, ignore_index=True)
    scores["year"] = scores["date"].dt.year
    return scores


def load_features(start: str = "2021-06-01") -> pd.DataFrame:
    """The fifteen frozen features over the scored years, from the train cache.

    The cache is what training actually read, so a feature-value statement made
    here is a statement about the model's inputs, not a reimplementation that
    might differ. Cached as float32 and rebuilt only if the cache is missing.

    The cache directory accumulates one vintage per preparation run, so the same
    security has one file per run and a bare glob reads every vintage at once
    (about 42M rows before the date filter -- enough to exhaust this machine).
    ``preparation.json`` of the production run lists the exact 5,393 files that
    run read, and their window already spans 2021-03 to 2026-10. Reading that
    list is both smaller and more faithful than globbing the directory: the
    overlapping vintages were checked to carry identical values, so nothing is
    lost by taking the one set the fixed model was actually trained on.
    """
    cache = TMP / "features_2021_2026.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
        frame["date"] = pd.to_datetime(frame["date"])
        return frame
    manifest = RUNS / FIXED_RUN / "preparation.json"
    if manifest.exists():
        sources = json.loads(manifest.read_text(encoding="utf-8")).get("sources", [])
        paths = [Path(s["feature_cache"]) for s in sources if s.get("feature_cache")]
    else:
        paths = sorted((ROOT / "data/market/features").glob("*.parquet"))
    if not paths:
        raise RuntimeError("特征缓存里没有可用的分区")

    TMP.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp(start)
    pieces = []
    for path in paths:
        if not path.exists():
            continue
        frame = pd.read_parquet(path, columns=["date", "symbol", *FEATURES])
        frame = frame.loc[frame["date"] >= cutoff]
        if not frame.empty:
            for column in FEATURES:
                frame[column] = frame[column].astype("float32")
            pieces.append(frame)
    if not pieces:
        raise RuntimeError("特征缓存里没有落在窗口内的数据")
    out = pd.concat(pieces, ignore_index=True)
    out["symbol"] = normalise(out["symbol"])
    out["date"] = pd.to_datetime(out["date"])
    out = out.drop_duplicates(["date", "symbol"], keep="last").reset_index(drop=True)
    out.to_parquet(cache, index=False)
    return out


def load_fixed_model():
    path = RUNS / FIXED_RUN / f"h{FIXED_HORIZON}" / "model.joblib"
    if not path.exists():
        raise RuntimeError(f"没有已存模型：{path}")
    model = joblib.load(path)
    return model


def daily_top_volatility(day: pd.DataFrame, score_col: str = "score",
                         quantile: float = 0.9) -> dict | None:
    """Volatility percentile of the day's top names, plus the market's own level.

    The percentile is computed *within the day's cross-section*, which is what
    makes it comparable across years: 0.5 means "the picks are an average-volatility
    name today", regardless of whether the market's absolute volatility moved.
    """
    usable = day.dropna(subset=[score_col, "volatility_20", "range_pct"])
    if len(usable) < 100:
        return None
    threshold = usable[score_col].quantile(quantile)
    top = usable[score_col] >= threshold
    picked = usable.loc[top]
    if picked.empty:
        return None
    return {
        "vol_pct": float(usable["volatility_20"].rank(pct=True)[top].mean()),
        "range_pct_pct": float(usable["range_pct"].rank(pct=True)[top].mean()),
        "market_vol_median": float(usable["volatility_20"].median()),
        "market_vol_mean": float(usable["volatility_20"].mean()),
        "market_vol_p90": float(usable["volatility_20"].quantile(0.9)),
        "market_range_median": float(usable["range_pct"].median()),
        "picked_vol_median": float(picked["volatility_20"].median()),
        "n": int(len(usable)),
    }


def summarise(records: list[dict]) -> dict:
    if not records:
        return {}
    frame = pd.DataFrame(records)
    out = {}
    for column in frame.columns:
        series = frame[column].astype(float).dropna()
        if series.empty:
            continue
        se = series.std(ddof=1) / np.sqrt(len(series)) if len(series) > 1 else float("nan")
        out[column] = {"mean": float(series.mean()), "se": float(se),
                       "t": float(series.mean() / se) if se and se > 0 else float("nan"),
                       "sessions": int(len(series))}
    return out


def run_observed(scores: pd.DataFrame, features: pd.DataFrame) -> dict:
    """The round-6 number, recomputed here so the rest of the file can be checked."""
    merged = scores.merge(features, on=["date", "symbol"], how="inner")
    rows = []
    for year in YEARS:
        group = merged.loc[merged["year"].eq(year)]
        records = [r for _, day in group.groupby("date", observed=True)
                   if (r := daily_top_volatility(day)) is not None]
        rows.append({"year": year, **{k: v["mean"] for k, v in summarise(records).items()},
                     "sessions": len(records)})
    return {"by_year": rows}


def run_fixed_model(scores: pd.DataFrame, features: pd.DataFrame, model) -> dict:
    """A. Hold the weights fixed; let only the inputs move.

    The saved model was trained through 2025-09. Applying it to 2022 does not
    reproduce the 2022 production score (that model had never seen 2022), but it
    does answer a clean question: if the *same* rule were applied to each year's
    cross-section, would it pick quieter names over time? A yes means the drift
    lives in the features, not in the refitting.
    """
    merged = scores.merge(features, on=["date", "symbol"], how="inner")
    usable = merged.dropna(subset=FEATURES)
    usable = usable.copy()
    usable["fixed_score"] = model.estimator.predict(
        usable[FEATURES].astype("float64"), num_iteration=model.best_iteration)
    rows = []
    for year in YEARS:
        group = usable.loc[usable["year"].eq(year)]
        records = [r for _, day in group.groupby("date", observed=True)
                   if (r := daily_top_volatility(day, "fixed_score")) is not None]
        summary = summarise(records)
        rows.append({"year": year,
                     "fixed_vol_pct": summary.get("vol_pct", {}).get("mean", float("nan")),
                     "fixed_range_pct": summary.get("range_pct_pct", {}).get("mean", float("nan")),
                     "sessions": len(records)})
    # Agreement between the fixed score and the production score, per year: if
    # this is high, the fixed-model test is close to the observed one and its
    # counterfactual is informative; if low, they are asking different questions.
    agreement = []
    for year in YEARS:
        group = usable.loc[usable["year"].eq(year)]
        daily = [g["fixed_score"].corr(g["score"], method="spearman")
                 for _, g in group.groupby("date", observed=True) if len(g) >= 100]
        agreement.append({"year": year,
                          "rank_corr_fixed_vs_production": float(np.nanmean(daily))})
    return {"by_year": rows, "agreement": agreement}


def run_fixed_rule(features: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """B. Hold the *rule* fixed instead of the weights.

    A linear score built from each feature's own in-sample rank IC sign and
    magnitude, frozen once over 2022-2026 and then applied unchanged to every
    year. This is a deliberately crude model -- it has no interactions and no
    refitting -- which is the point: if even a frozen linear rule picks quieter
    names over time, the drift is a property of the cross-section, not of
    gradient boosting.
    """
    merged = scores.merge(features, on=["date", "symbol"], how="inner")
    merged = merged.dropna(subset=[*FEATURES, "target"]).copy()

    # Freeze the weights on the whole window so the rule cannot drift by
    # construction. Sign and size come from the pooled daily rank IC.
    weights = {}
    for column in FEATURES:
        daily = []
        for _, day in merged.groupby("date", observed=True):
            if len(day) < 100 or day[column].nunique() < 3:
                continue
            daily.append(day[column].corr(day["target"], method="spearman"))
        series = pd.Series(daily, dtype="float64").dropna()
        weights[column] = float(series.mean()) if len(series) >= 20 else 0.0

    # Standardise within the day so the linear score is a rank-like blend and
    # does not depend on a feature's absolute scale, which itself drifts.
    def day_score(day: pd.DataFrame) -> pd.Series:
        total = pd.Series(0.0, index=day.index)
        for column, weight in weights.items():
            if weight == 0.0:
                continue
            ranked = day[column].rank(pct=True) - 0.5
            total = total + weight * ranked
        return total

    scored_days = []
    for date, day in merged.groupby("date", observed=True):
        if len(day) < 100:
            continue
        piece = day.copy()
        piece["linear_score"] = day_score(day)
        scored_days.append(piece)
    scored = pd.concat(scored_days, ignore_index=True)

    rows = []
    for year in YEARS:
        group = scored.loc[scored["year"].eq(year)]
        records = [r for _, day in group.groupby("date", observed=True)
                   if (r := daily_top_volatility(day, "linear_score")) is not None]
        summary = summarise(records)
        rows.append({"year": year,
                     "rule_vol_pct": summary.get("vol_pct", {}).get("mean", float("nan")),
                     "rule_range_pct": summary.get("range_pct_pct", {}).get("mean", float("nan")),
                     "sessions": len(records)})
    return {"weights": weights, "by_year": rows}


def run_shap(features: pd.DataFrame, scores: pd.DataFrame, model) -> dict:
    """C. Which feature's contribution to being picked drifted?

    Exact tree SHAP (``pred_contrib``) on the fixed model, one row per
    date/symbol. The question is not "which feature matters most" but "which
    feature's contribution differs between the names the model picks and the
    market average, and did that difference move year by year".

    ``contribution_gap`` is mean SHAP over the day's top decile minus mean SHAP
    over the whole day. It says how much each feature pushes a name *into* the
    top. A shrinking negative gap on a volatility feature means volatility stopped
    being what disqualifies a name -- which is the mechanism the drift implies.
    """
    merged = scores.merge(features, on=["date", "symbol"], how="inner")
    merged = merged.dropna(subset=FEATURES).copy()
    merged["fixed_score"] = model.estimator.predict(
        merged[FEATURES].astype("float64"), num_iteration=model.best_iteration)

    # One year at a time: the contribution matrix is 15 float64 columns over
    # every scored row, and materialising all five years at once doubles the
    # peak memory of the run for no analytic gain.
    rows = []
    for year in YEARS:
        group = merged.loc[merged["year"].eq(year)].copy()
        if group.empty:
            continue
        contrib = model.estimator.predict(group[FEATURES].astype("float64"),
                                          num_iteration=model.best_iteration,
                                          pred_contrib=True)
        # Prefixed so the contribution columns cannot collide with the raw
        # feature columns of the same name in the frame below.
        shap = pd.DataFrame(contrib[:, :len(FEATURES)],
                            columns=[f"shap::{c}" for c in FEATURES], index=group.index)
        group = pd.concat([group, shap], axis=1)

        # Two definitions of "picked" matter here. The production score is what
        # the strategy actually held, but in 2023 its rank correlation with the
        # fixed model's score is near zero, so a gap measured against the
        # production top answers "what the fixed model thinks of the names the
        # *other* model chose". The fixed-score top answers the cleaner
        # question -- "which feature's push into the top moved" -- and is the
        # one to read for drift. Both are recorded because the difference
        # between them is itself informative: it is the model-to-model gap.
        gaps = {column: [] for column in FEATURES}
        gaps_fixed = {column: [] for column in FEATURES}
        abs_share = {column: [] for column in FEATURES}
        for _, day in group.groupby("date", observed=True):
            if len(day) < 100:
                continue
            top = day["score"] >= day["score"].quantile(0.9)
            top_fixed = day["fixed_score"] >= day["fixed_score"].quantile(0.9)
            if top.sum() == 0 or top_fixed.sum() == 0:
                continue
            total_abs = max(1e-12, day[[f"shap::{c}" for c in FEATURES]].abs().mean().sum())
            for column in FEATURES:
                attribution = day[f"shap::{column}"]
                gaps[column].append(float(attribution[top].mean() - attribution.mean()))
                gaps_fixed[column].append(float(attribution[top_fixed].mean() - attribution.mean()))
                # Share of the day's total absolute attribution, so a feature
                # whose overall influence shrank is visible separately from a
                # feature whose direction toward the top changed.
                abs_share[column].append(float(attribution.abs().mean() / total_abs))
        rows.append({
            "year": year,
            "contribution_gap": {k: float(np.nanmean(v)) for k, v in gaps.items() if v},
            "contribution_gap_fixed_top": {k: float(np.nanmean(v)) for k, v in gaps_fixed.items() if v},
            "abs_share": {k: float(np.nanmean(v)) for k, v in abs_share.items() if v},
        })
        del group, shap
    return {"by_year": rows}


def run_label_dispersion(scores: pd.DataFrame) -> dict:
    """D. Did the label's own scale move?

    ``target`` is the forward return minus that day's cross-sectional mean. An L2
    objective weights a row by the square of its residual, so if the dispersion of
    the target shrank, the same feature edge is worth less and the fit is pulled
    toward the bulk of the distribution. This is a mechanical channel: it does not
    require the model to "prefer" anything.
    """
    rows = []
    for year in YEARS:
        group = scores.loc[scores["year"].eq(year)]
        daily_sd, daily_iqr, daily_range = [], [], []
        for _, day in group.groupby("date", observed=True):
            target = day["target"].astype(float).dropna()
            if len(target) < 100:
                continue
            daily_sd.append(float(target.std(ddof=0)))
            daily_iqr.append(float(target.quantile(0.75) - target.quantile(0.25)))
            daily_range.append(float(target.max() - target.min()))
        rows.append({"year": year,
                     "target_sd": float(np.mean(daily_sd)) if daily_sd else float("nan"),
                     "target_iqr": float(np.mean(daily_iqr)) if daily_iqr else float("nan"),
                     "target_range": float(np.mean(daily_range)) if daily_range else float("nan"),
                     "sessions": len(daily_sd)})
    return {"by_year": rows}


def run_window_preference(scores: pd.DataFrame, features: pd.DataFrame) -> dict:
    """Which *training window* produced the quiet picks?

    A refitted model is a function of the rows it was trained on, so the drift
    in its picks has to come from a change in that training set. The round-6
    observable ``picked_vol_median / market_vol_median`` says how quiet the
    picks were relative to the market *that year*. If that ratio tracks the
    market's own quietness 756+252 sessions earlier, the model is fitting the
    recent regime it was handed; if it tracks the same year, something else is
    going on.
    """
    merged = scores.merge(features, on=["date", "symbol"], how="inner")
    usable = merged.dropna(subset=["score", "volatility_20"])
    sessions = np.sort(usable["date"].unique())
    # One row per session: the market's median volatility and the picks' median.
    daily = (usable.groupby("date", observed=True)
             .apply(lambda d: pd.Series({
                 "picked": d.loc[d["score"] >= d["score"].quantile(0.9), "volatility_20"].median(),
                 "market": d["volatility_20"].median()}),
                 include_groups=False)
             .reindex(sessions))
    daily["ratio"] = daily["picked"] / daily["market"]
    # The split is 750 train + 246 validation sessions before each evaluation
    # year, so the data that shaped a year's picks ends roughly 250-1,000
    # sessions earlier. 1008 is the full train+validation offset.
    daily["market_lag_train"] = daily["market"].shift(1008)
    daily["market_lag_valid"] = daily["market"].shift(252)

    rows = []
    for year in YEARS:
        part = daily.loc[daily.index.year == year].dropna(subset=["ratio"])
        if part.empty:
            continue
        rows.append({
            "year": year,
            "picked_vol_median": float(part["picked"].median()),
            "market_vol_median": float(part["market"].median()),
            "ratio": float(part["ratio"].median()),
            "corr_ratio_vs_same_year_market": float(part["ratio"].corr(part["market"])),
            "corr_ratio_vs_train_window_market": float(part["ratio"].corr(part["market_lag_train"])),
            "sessions": int(len(part)),
        })

    # Annual level comparison: how quiet was the market during each evaluation
    # year, and during the train/validation block that preceded it. A year whose
    # window was much quieter than its own market is a window-fit story; a year
    # whose picks are quiet while its window was not is a different story.
    annual = []
    for year in YEARS:
        part = daily.loc[daily.index.year == year]
        if part.empty:
            continue
        # Sessions before this year's first evaluation date.
        prior = daily.loc[daily.index < pd.Timestamp(f"{year}-01-01")]
        train_block = prior.tail(1008)
        annual.append({
            "year": year,
            "eval_market_median": float(part["market"].median()),
            "train_block_market_median": float(train_block["market"].median()) if len(train_block) else float("nan"),
            "train_block_sessions": int(len(train_block)),
            "ratio": float(part["ratio"].median()),
            "train_market_minus_eval": (float(train_block["market"].median()) - float(part["market"].median()))
                                        if len(train_block) else float("nan"),
        })
    return {"by_year": rows, "window_levels": annual}


def run_quarterly(merged: pd.DataFrame, score_col: str) -> dict:
    """The same volatility percentile at quarterly resolution.

    The annual series cannot say *when* the drift happened -- a step in 2023 Q3
    and a smooth slide average out to the same yearly number. Quarters can.
    """
    frame = merged.copy()
    frame["quarter"] = frame["date"].dt.to_period("Q").astype(str)
    rows = []
    for quarter, group in frame.groupby("quarter", observed=True):
        records = [r for _, day in group.groupby("date", observed=True)
                   if (r := daily_top_volatility(day, score_col)) is not None]
        if not records:
            continue
        rows.append({"quarter": quarter,
                     "vol_pct": float(np.mean([r["vol_pct"] for r in records])),
                     "sessions": len(records)})
    return {"by_quarter": rows}


def run_market_volatility(features: pd.DataFrame) -> dict:
    """The market's own volatility level, unconditional.

    If the whole cross-section got quieter, a rule that always picks the quietest
    names would show a falling percentile for free -- so the percentile is computed
    within the day, and this table exists to show whether the *level* moved anyway.
    """
    rows = []
    for year in YEARS:
        group = features.loc[features["date"].dt.year.eq(year)]
        vol = group["volatility_20"].dropna()
        rng = group["range_pct"].dropna()
        if vol.empty:
            continue
        rows.append({"year": year,
                     "vol_median": float(vol.median()), "vol_mean": float(vol.mean()),
                     "vol_p90": float(vol.quantile(0.9)),
                     "range_median": float(rng.median()),
                     "rows": int(len(vol))})
    return {"by_year": rows}


def run_feature_drift(features: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Do the features themselves move, and does the pick's position within them?

    Two different drifts are separated here. ``raw`` is the cross-sectional
    distribution of the feature; ``pick_z`` is where the model's top decile sits
    inside that distribution, in units of the day's own standard deviation. A
    stable ``pick_z`` with a moving ``raw`` means the model follows the market; a
    moving ``pick_z`` means the model's preference changed.
    """
    merged = scores.merge(features, on=["date", "symbol"], how="inner")
    merged = merged.dropna(subset=FEATURES)
    rows = []
    for year in YEARS:
        group = merged.loc[merged["year"].eq(year)]
        raw = {column: [] for column in FEATURES}
        pick_z = {column: [] for column in FEATURES}
        for _, day in group.groupby("date", observed=True):
            if len(day) < 100:
                continue
            top = day["score"] >= day["score"].quantile(0.9)
            for column in FEATURES:
                values = day[column]
                sd = values.std(ddof=0)
                raw[column].append(float(values.median()))
                if sd and np.isfinite(sd) and top.sum():
                    pick_z[column].append(float(((day.loc[top, column] - values.mean()) / sd).mean()))
        rows.append({"year": year,
                     "raw_median": {k: float(np.nanmean(v)) for k, v in raw.items() if v},
                     "pick_z": {k: float(np.nanmean(v)) for k, v in pick_z.items() if v}})
    return {"by_year": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", default=str(OUT / "vol_drift.json"))
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)

    print("[0] 载入分数与特征", flush=True)
    scores = load_scores()
    features = load_features()
    print(f"    scores {len(scores):,} rows, features {len(features):,} rows", flush=True)

    print("[1] 复现第 6 轮的波动率分位", flush=True)
    result = {"meta": {"years": list(YEARS), "fixed_run": FIXED_RUN,
                       "fixed_horizon": FIXED_HORIZON,
                       "features": list(FEATURES),
                       "score_rows": int(len(scores)),
                       "feature_rows": int(len(features))}}
    result["observed"] = run_observed(scores, features)
    for row in result["observed"]["by_year"]:
        print(f"  {row['year']}  波动率分位 {row['vol_pct']:.3f}  "
              f"振幅分位 {row['range_pct_pct']:.3f}  市场波动中位 {row['market_vol_median']:.4f}",
              flush=True)

    print("[2] A. 固定模型（2025-09 训练）打分各年", flush=True)
    model = load_fixed_model()
    result["fixed_model"] = run_fixed_model(scores, features, model)
    for row, agr in zip(result["fixed_model"]["by_year"], result["fixed_model"]["agreement"]):
        print(f"  {row['year']}  固定模型波动率分位 {row['fixed_vol_pct']:.3f}  "
              f"与生产分数秩相关 {agr['rank_corr_fixed_vs_production']:.3f}", flush=True)

    print("[3] B. 冻结线性规则打分各年", flush=True)
    result["fixed_rule"] = run_fixed_rule(features, scores)
    for row in result["fixed_rule"]["by_year"]:
        print(f"  {row['year']}  规则波动率分位 {row['rule_vol_pct']:.3f}", flush=True)

    print("[4] C. 精确树 SHAP：哪个特征的贡献在漂", flush=True)
    result["shap"] = run_shap(features, scores, model)
    for row in result["shap"]["by_year"]:
        gap = row["contribution_gap"]
        top = sorted(gap.items(), key=lambda kv: abs(kv[1]), reverse=True)[:4]
        print(f"  {row['year']}  " + "  ".join(f"{k}={v:+.5f}" for k, v in top), flush=True)

    print("[5] D. 标签离散度", flush=True)
    result["label_dispersion"] = run_label_dispersion(scores)
    for row in result["label_dispersion"]["by_year"]:
        print(f"  {row['year']}  target sd {row['target_sd']:.5f}  "
              f"IQR {row['target_iqr']:.5f}", flush=True)

    print("[6] 市场波动率水平与特征漂移", flush=True)
    result["market_volatility"] = run_market_volatility(features)
    result["feature_drift"] = run_feature_drift(features, scores)

    print("[7] 训练窗口偏好与季度剖面", flush=True)
    result["window_preference"] = run_window_preference(scores, features)
    observed_merged = scores.merge(features, on=["date", "symbol"], how="inner")
    result["quarterly_observed"] = run_quarterly(observed_merged, "score")
    fixed_merged = observed_merged.dropna(subset=FEATURES).copy()
    fixed_merged["fixed_score"] = model.estimator.predict(
        fixed_merged[FEATURES].astype("float64"), num_iteration=model.best_iteration)
    result["quarterly_fixed_model"] = run_quarterly(fixed_merged, "fixed_score")
    for row in result["window_preference"]["window_levels"]:
        print(f"  {row['year']}  评测年市场波动中位 {row['eval_market_median']:.4f}  "
              f"训练窗 {row['train_block_market_median']:.4f}  "
              f"训练窗更安静 {row['train_market_minus_eval']:+.4f}  "
              f"选中/市场比 {row['ratio']:.3f}", flush=True)

    Path(args.report).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float),
                                 encoding="utf-8")
    print(f"\n[report] {args.report}", flush=True)


if __name__ == "__main__":
    main()
