"""Why does the top of the ranking get worse every year?

Round 4 established the shape: the model's top decile degrades monotonically
from +0.0009 (2022) to -0.0299 (2026). It did not establish the cause. Before
spending the last of the experiment budget on a new objective function, it is
worth knowing whether the top is failing because the *inputs* changed, because
the *composition* of the top changed, or because the training regime changed.

Four hypotheses, each with a test that can distinguish it:

``H1  features decay``
    Individual features lose their ability to rank forward returns. Test: the
    standalone rank IC of each of the frozen fifteen, computed year by year on
    exactly the same rows the model scores.

``H2  composition shifts``
    The model does not rank badly; it ranks a *different kind of stock* as time
    passes, and that kind stopped working. Test: profile the top decile's mean
    feature values by year and look for drift.

``H3  the top is too narrow``
    Correlation inside a 500-name top decile is dominated by a handful of
    outliers rather than by the ranking itself. Test: compare Pearson (which
    outliers drive) against Spearman (which they do not), year by year.

``H4  training regime``
    The result is an artefact of how each window is trained -- in particular the
    fixed 756-observation training length, which means later windows train on a
    more recent (and possibly more different) regime. Test: re-run one recent
    window with a much longer training history and see whether the top recovers.

None of these trains a model except H4, and none touches ``market_training`` or
the experiment ledger. Everything else reads predictions that already exist.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_stock.data import PROJECT_ROOT
from quant_stock.features import FEATURES

ROOT = PROJECT_ROOT
OUT = ROOT / "outputs" / "market" / "top_diagnosis"

#: Cache files are keyed by ``EXCHANGE:CODE``; the replay frames use the bare
#: six-digit code. Both normalisations live here so they cannot drift apart.
def normalise_symbol(series: pd.Series) -> pd.Series:
    return series.astype(str).str.split(":").str[-1].str.zfill(6)


def load_frozen(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """The fifteen frozen features and the label, from the feature cache.

    `evaluation_predictions.parquet` carries only date/symbol/score/target, so a
    diagnosis of *why* the score fails to rank needs the feature values the
    model actually saw. The cache is what training read, so it is the authority.
    """
    frames = []
    for path in (ROOT / "data/market/features").glob("*.parquet"):
        frame = pd.read_parquet(path)
        if frame.empty:
            continue
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.loc[(frame["date"] >= start) & (frame["date"] <= end)]
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise RuntimeError("特征缓存里没有落在窗口内的数据")
    out = pd.concat(frames, ignore_index=True)
    out["symbol"] = normalise_symbol(out["symbol"])
    return out.drop_duplicates(["date", "symbol"], keep="last")


def yearly_ic(panel: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Standalone rank IC of each column, computed per year of the window.

    Per-session Spearman, averaged. This asks whether a feature still separates
    good names from bad *on its own*, independent of the model -- the model could
    hide a feature's decline by leaning on others.
    """
    rows = []
    for column in columns:
        usable = panel.dropna(subset=[column, "target"])
        if usable.empty:
            continue
        daily = []
        for _, day in usable.groupby("date", observed=True):
            if len(day) < 100 or day[column].nunique() < 3:
                continue
            daily.append(day[column].corr(day["target"], method="spearman"))
        series = pd.Series(daily, dtype="float64").dropna()
        if len(series) < 20 or series.std(ddof=1) == 0:
            continue
        rows.append({"feature": column, "ic": float(series.mean()),
                     "t": float(series.mean() / (series.std(ddof=1) / np.sqrt(len(series)))),
                     "sessions": int(len(series))})
    # An empty result must still carry its columns: the caller reads ``feature``
    # and ``ic`` by name, and a column-less frame turns a missing-data year into
    # a KeyError that looks like a bug in the caller.
    return pd.DataFrame(rows, columns=["feature", "ic", "t", "sessions"])


def diagnose(replay_json: Path) -> dict:
    windows = json.loads(replay_json.read_text(encoding="utf-8"))["windows"]
    report: dict = {"windows": [], "hypotheses": {}}

    per_year_ic: dict[str, dict[str, float]] = {}
    per_year_top: dict[str, dict[str, float]] = {}

    for window in windows:
        start = pd.Timestamp(window["eval_start"])
        end = pd.Timestamp(window["eval_end"])
        label = window["eval_end"][:4]

        predictions = load_predictions(start, end)
        frozen = load_frozen(start, end)
        merged = predictions.merge(frozen, on=["date", "symbol"], how="inner")
        merged = merged.dropna(subset=["target"])

        # --- H1: does each feature still rank? ---------------------------------
        ic = yearly_ic(merged, list(FEATURES))
        per_year_ic[label] = dict(zip(ic["feature"], ic["ic"]))

        # --- H2: what does the top decile look like now? -----------------------
        top_frames = []
        for _, day in merged.groupby("date", observed=True):
            if len(day) < 100:
                continue
            cut = max(1, len(day) // 10)
            top_frames.append(day.nlargest(cut, "score")[list(FEATURES)])
        if not top_frames:
            raise RuntimeError(f"{label} 窗口内没有可用的横截面")
        # Concatenate then average: averaging each session's row into a Series
        # and stacking those loses the feature names, which the profile needs.
        profile = pd.concat(top_frames, ignore_index=True).mean()
        per_year_top[label] = {name: float(profile[name]) for name in FEATURES}

        # Whole-market baseline for the same features, so drift is separable
        # from a general market-level shift.
        market = merged[list(FEATURES)].mean()

        # --- H3: is the top correlation outlier-driven? ------------------------
        pearson, spearman = [], []
        for _, day in merged.groupby("date", observed=True):
            day = day.dropna(subset=["score", "target"])
            if len(day) < 100:
                continue
            top = day.nlargest(max(1, len(day) // 10), "score")
            if top["score"].nunique() < 2 or top["target"].nunique() < 2:
                continue
            pearson.append(top["score"].corr(top["target"]))
            spearman.append(top["score"].corr(top["target"], method="spearman"))

        record = {
            "year": label,
            "eval_start": window["eval_start"], "eval_end": window["eval_end"],
            "sessions": window["eval_sessions"], "trees": window["trees"],
            "top10_pearson": float(np.nanmean(pearson)),
            "top10_spearman": float(np.nanmean(spearman)),
            "top10_decile_return": float(window["deciles"][0]),
            "bottom_decile_return": float(window["deciles"][-1]),
            "rank_ic": float(window["rank_ic"]),
            "rows": int(len(merged)),
        }
        report["windows"].append(record)

        report.setdefault("feature_profile", {})[label] = {
            "top": per_year_top[label],
            "market": {name: float(market[name]) for name in FEATURES},
        }
        print(f"[{label}] top10 P={record['top10_pearson']:+.4f} "
              f"S={record['top10_spearman']:+.4f} trees={record['trees']} "
              f"rows={record['rows']:,}", flush=True)

    # --- H1 summary: is the decline broad or concentrated? ---------------------
    ic_frame = pd.DataFrame(per_year_ic).reindex(FEATURES)
    ic_frame.index.name = "feature"
    report["hypotheses"]["H1_feature_ic_by_year"] = ic_frame.round(6).reset_index().to_dict("records")
    drift = (ic_frame.T.iloc[-1] - ic_frame.T.iloc[0]).sort_values()
    report["hypotheses"]["H1_ic_change_2022_to_2026"] = {k: float(v) for k, v in drift.items()}

    # --- H2 summary: how far did the top's composition move? ------------------
    drift_rows = []
    for name in FEATURES:
        top_series = [report["feature_profile"][y]["top"][name] for y in per_year_ic]
        market_series = [report["feature_profile"][y]["market"][name] for y in per_year_ic]
        scale = float(np.nanstd(market_series))
        drift_rows.append({
            "feature": name,
            "top_2022": top_series[0], "top_last": top_series[-1],
            # Measured in market-wide standard deviations so features on
            # different scales are comparable.
            "top_shift_sd": (top_series[-1] - top_series[0]) / scale if scale else float("nan"),
        })
    report["hypotheses"]["H2_top_composition_drift"] = drift_rows
    return report


def load_predictions(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Replay scores for one window, recomputed and cached beside the report.

    ``market_regime_replay.py`` reports aggregate metrics but does not persist
    the per-row scores, so the diagnosis has to regenerate them. They are cached
    to parquet so a second diagnosis run is free.
    """
    cache = OUT / "scores" / f"{start.date()}_{end.date()}.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
        frame["date"] = pd.to_datetime(frame["date"])
        # The replay frame keys securities as ``EXCHANGE:CODE``. Normalise on the
        # way out of the cache too, not only when it is written, so a file
        # written by an earlier version cannot silently merge to zero rows.
        frame["symbol"] = normalise_symbol(frame["symbol"])
        return frame

    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from market_regime_replay import run_window
    from quant_stock.market_training import DEFAULT_SETTINGS, prepare_samples

    settings = {**DEFAULT_SETTINGS}
    coverage = json.loads((ROOT / "outputs/market/coverage.json").read_text(encoding="utf-8"))
    data, dates, _ = prepare_samples(ROOT, coverage, settings, end)
    _, scored = run_window(data, dates, 5, start, end, settings)
    scored = scored[["date", "symbol", "score", "target"]].copy()
    scored["symbol"] = normalise_symbol(scored["symbol"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(cache, index=False)
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", default=str(ROOT / "outputs/market/regime_replay/regime_replay.json"))
    parser.add_argument("--report", default=str(OUT / "top_diagnosis.json"))
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    report = diagnose(Path(args.replay))
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float),
                                 encoding="utf-8")

    print("\n=== H1: 各特征逐年 rank IC（2022 → 2026）===", flush=True)
    frame = pd.DataFrame(report["hypotheses"]["H1_feature_ic_by_year"]).set_index("feature")
    print(frame.to_string(float_format=lambda x: f"{x:+.4f}"), flush=True)

    print("\n=== H3: 顶端相关，Pearson vs Spearman ===", flush=True)
    for row in report["windows"]:
        gap = row["top10_pearson"] - row["top10_spearman"]
        print(f"  {row['year']}  Pearson {row['top10_pearson']:+.4f}  "
              f"Spearman {row['top10_spearman']:+.4f}  差 {gap:+.4f}", flush=True)

    print(f"\n[report] {args.report}", flush=True)


if __name__ == "__main__":
    main()
