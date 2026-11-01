"""Why is the right tail of the top decile thinning? (round 6, step 2)

Round 5 measured the thinning -- within the top decile, the daily share of
cross-sectional excess returns above z>2 fell from 3.50% (2022) to 2.26% (2026),
about -35%, consistently across four thresholds. It did not say where it came
from. Four candidates, each with a test that can come out against it:

``C1  new listings``
    Newer names are younger, more volatile, and are often excluded from the
    model's top by construction. If the *unconditional* tail thinned too, the
    cause is market-wide, not the model's selection. If only the *conditional*
    tail thinned, the model is picking the wrong names. Test: decompose into
    unconditional tail density vs conditional-on-score tail density.

``C2  board / limit-band composition``
    STAR and post-2020 ChiNext names have 20% bands and can produce much larger
    five-day moves. If the top decile's board mix shifted away from them, the
    tail thins mechanically. Test: board mix of the top decile by year, and tail
    density within each board.

``C3  the selected names lost their upside``
    The model's top decile may still be the same kind of stock, but that kind
    may no longer produce explosive moves. Test: within the top decile, compare
    the tail density of the model's picks against a random draw of the same
    size from the same board mix.

``C4  measurement``
    The z-score is defined against that day's cross-section. If the
    cross-section's own dispersion changed, a fixed z threshold means a
    different absolute return each year. Test: report the tail in raw excess
    return terms as well, and check whether the conclusion survives.

Uses the round-6 full-history panel plus the round-5 score caches. Trains
nothing; zero budget.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

TMP = ROOT / "_tmp" / "ic_regime"
OUT = ROOT / "outputs" / "market" / "ic_regime"
SCORES = ROOT / "outputs" / "market" / "top_diagnosis" / "scores"


def load_scores() -> pd.DataFrame:
    frames = []
    for path in sorted(SCORES.glob("*.parquet")):
        frame = pd.read_parquet(path)
        frame["date"] = pd.to_datetime(frame["date"])
        frame["symbol"] = frame["symbol"].astype(str).str.split(":").str[-1].str.zfill(6)
        frame["year"] = frame["date"].dt.year
        frames.append(frame)
    if not frames:
        raise RuntimeError(f"没有分数缓存：{SCORES}")
    return pd.concat(frames, ignore_index=True)


def tail_stats(frame: pd.DataFrame, label: str) -> dict:
    """Daily tail density, averaged over sessions (the round-5 convention).

    ``z`` is the standardised excess return within the day's cross-section, so
    a fixed threshold means the same thing every year *relative to that day*.
    ``raw`` is the unstandardised excess return, which is what a portfolio
    actually earns; both are reported because they can disagree.
    """
    daily = {f"z>{k}": [] for k in (2, 3, 4)}
    daily.update({f"raw>{k}%": [] for k in (5, 10, 15)})
    for _, day in frame.groupby("date", observed=True):
        if len(day) < 100:
            continue
        target = day["target"].astype(float)
        sd = target.std(ddof=0)
        if not sd or not np.isfinite(sd):
            continue
        z = (target - target.mean()) / sd
        for k in (2, 3, 4):
            daily[f"z>{k}"].append(float((z > k).mean()))
        for k in (5, 10, 15):
            daily[f"raw>{k}%"].append(float((target > k / 100).mean()))
    out = {key: float(np.mean(values)) if values else float("nan")
           for key, values in daily.items()}
    out["sessions"] = int(len(daily["z>2"]))
    out["label"] = label
    return out


def standardization_audit(scores: pd.DataFrame) -> dict:
    """Is the round-5 "-35%" a real thinning or an artefact of the z denominator?

    Round 5 standardised each day's excess return by the *whole market's*
    standard deviation, then measured how often the top decile exceeded 2.
    That mixes two things: how often the model's picks make an extreme move,
    and how volatile the picks are relative to the market. If the model's top
    decile became less volatile than the market (``sd_ratio`` falling), the same
    absolute move stops clearing the fixed z threshold, and the "density" falls
    with no change in the underlying tail at all.

    Three measures are reported side by side, plus raw absolute thresholds that
    involve no standardisation at all.
    """
    rows = []
    for year, group in scores.groupby("year", observed=True):
        records = {k: [] for k in ("z_all", "z_own", "raw5", "raw10", "raw15", "raw20")}
        ratios, means, medians, p95 = [], [], [], []
        for _, day in group.groupby("date", observed=True):
            if len(day) < 100:
                continue
            target = day["target"].astype(float)
            sd_all = target.std(ddof=0)
            if not sd_all or not np.isfinite(sd_all):
                continue
            top = day["score"] >= day["score"].quantile(0.9)
            picked = target[top]
            sd_top = picked.std(ddof=0)
            z_all = (target - target.mean()) / sd_all
            records["z_all"].append(float((z_all[top] > 2).mean()))
            if sd_top and np.isfinite(sd_top):
                records["z_own"].append(float(((picked - picked.mean()) / sd_top > 2).mean()))
            for k in (5, 10, 15, 20):
                records[f"raw{k}"].append(float((picked > k / 100).mean()))
            ratios.append(float(sd_top / sd_all) if sd_all else np.nan)
            means.append(float(picked.mean())); medians.append(float(picked.median()))
            p95.append(float(picked.quantile(0.95)))
        rows.append({
            "year": int(year),
            "sd_ratio": float(np.nanmean(ratios)),
            "z_all_gt2": float(np.mean(records["z_all"])),
            "z_own_gt2": float(np.mean(records["z_own"])) if records["z_own"] else float("nan"),
            "raw_gt5": float(np.mean(records["raw5"])),
            "raw_gt10": float(np.mean(records["raw10"])),
            "raw_gt15": float(np.mean(records["raw15"])),
            "raw_gt20": float(np.mean(records["raw20"])),
            "mean": float(np.mean(means)), "median": float(np.mean(medians)),
            "p95": float(np.mean(p95)),
        })
    return {"by_year": rows}


def volatility_preference(scores: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """What volatility percentile does the model's top decile actually sit in?

    This is the mechanism behind the round-5 "density" number. The fifteen
    frozen features are dominated by volatility and range measures with a
    *negative* IC (buy the quiet, oversold names), so the model has always
    leaned low-volatility. If that lean deepened, the picks' return distribution
    narrows relative to the market, and a fixed z threshold on a market-wide
    standard deviation reports fewer "extreme winners" -- with no change in how
    often the picks actually explode.
    """
    keys = panel[["date", "symbol", "volatility_20", "range_pct"]].copy()
    merged = scores.merge(keys, on=["date", "symbol"], how="inner")
    rows = []
    for year, group in merged.groupby("year", observed=True):
        vp, tp, ratio, mean, med = [], [], [], [], []
        for _, day in group.groupby("date", observed=True):
            if len(day) < 100 or day["volatility_20"].notna().sum() < 100:
                continue
            top = day["score"] >= day["score"].quantile(0.9)
            picked = day.loc[top]
            vp.append(float(day["volatility_20"].rank(pct=True)[top].mean()))
            tp.append(float(day["range_pct"].rank(pct=True)[top].mean()))
            if day["target"].std(ddof=0):
                ratio.append(float(picked["target"].std(ddof=0) / day["target"].std(ddof=0)))
            mean.append(float(picked["target"].mean())); med.append(float(picked["target"].median()))
        rows.append({"year": int(year),
                     "volatility_percentile": float(np.nanmean(vp)),
                     "range_percentile": float(np.nanmean(tp)),
                     "return_sd_ratio": float(np.nanmean(ratio)),
                     "mean_excess": float(np.nanmean(mean)),
                     "median_excess": float(np.nanmean(med))})
    return {"by_year": rows}


def unconditional(frame: pd.DataFrame) -> dict:
    """The whole cross-section, not just the model's top decile."""
    rows = []
    for year, group in frame.groupby("year", observed=True):
        stats = tail_stats(group, str(int(year)))
        stats["year"] = int(year)
        rows.append(stats)
    return {"by_year": rows}


def conditional(scores: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """The top decile of the model's score, merged with board and listing age."""
    keys = panel[["date", "symbol", "board", "ipo_date", "listing_age_days"]].copy()
    merged = scores.merge(keys, on=["date", "symbol"], how="inner")
    rows, boards = [], []
    for year, group in merged.groupby("year", observed=True):
        top_frames = []
        for _, day in group.groupby("date", observed=True):
            if len(day) < 100:
                continue
            top_frames.append(day.nlargest(max(1, len(day) // 10), "score"))
        if not top_frames:
            continue
        top = pd.concat(top_frames, ignore_index=True)
        stats = tail_stats(top, str(int(year)))
        stats["year"] = int(year)
        stats["rows"] = int(len(top))
        stats["median_age_days"] = float(top["listing_age_days"].median())
        rows.append(stats)

        mix = top.groupby("board", observed=True).size()
        mix = (mix / mix.sum()).to_dict()
        boards.append({"year": int(year), **{k: float(v) for k, v in mix.items()}})

        # Same-size random draw from the whole cross-section that day, matched
        # on board mix -- isolates "the model's picks" from "the board mix".
        controls = []
        for board, share in mix.items():
            pool = group.loc[group["board"].eq(board)]
            if pool.empty:
                continue
            n = int(round(share * len(top) / max(1, group["date"].nunique())))
            if n <= 0:
                continue
            sample = pool.sample(n=min(n * group["date"].nunique(), len(pool)),
                                 random_state=42 + int(year))
            controls.append(sample)
        if controls:
            control = pd.concat(controls, ignore_index=True)
            ctrl = tail_stats(control, f"{int(year)}_control")
            ctrl["year"] = int(year)
            ctrl["rows"] = int(len(control))
            rows.append(ctrl)
    return {"by_year": rows, "board_mix": boards}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", default=str(TMP / "panel_2015-01-05_2026-10-29.parquet"))
    parser.add_argument("--report", default=str(OUT / "tail_source.json"))
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(args.panel,
                            columns=["date", "symbol", "target", "board", "ipo_date",
                                     "listing_age_days", "volatility_20", "range_pct"])
    panel["date"] = pd.to_datetime(panel["date"])
    panel["year"] = panel["date"].dt.year

    print("[1] 无条件右尾密度（全市场横截面）", flush=True)
    result = {"unconditional": unconditional(panel)}

    scores = load_scores()
    print(f"[2] 条件右尾密度（模型 top 十分位，{len(scores):,} 行分数）", flush=True)
    result["conditional"] = conditional(scores, panel)

    print("[3] 标准化口径审计（第 5 轮 -35% 是否口径伪影）", flush=True)
    result["standardization"] = standardization_audit(scores)
    for row in result["standardization"]["by_year"]:
        print(f"  {row['year']}  sd比 {row['sd_ratio']:.3f}  z>2(全市场sd) "
              f"{row['z_all_gt2']:.3%}  z>2(自身sd) {row['z_own_gt2']:.3%}  "
              f"raw>10% {row['raw_gt10']:.3%}  raw>20% {row['raw_gt20']:.3%}", flush=True)

    print("[4] 模型选股的波动率偏好", flush=True)
    result["volatility_preference"] = volatility_preference(scores, panel)
    for row in result["volatility_preference"]["by_year"]:
        print(f"  {row['year']}  波动率分位 {row['volatility_percentile']:.3f}  "
              f"振幅分位 {row['range_percentile']:.3f}  "
              f"收益sd比 {row['return_sd_ratio']:.3f}  "
              f"均值 {row['mean_excess']:+.4f}  中位 {row['median_excess']:+.4f}", flush=True)

    # Board-level tail density: does the 20% band board still produce tails?
    board_rows = []
    for (year, board), group in panel.groupby(["year", "board"], observed=True):
        if len(group) < 5000:
            continue
        stats = tail_stats(group, f"{int(year)}_{board}")
        stats["year"] = int(year); stats["board"] = board
        board_rows.append(stats)
    result["by_board"] = board_rows

    Path(args.report).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float),
                                 encoding="utf-8")

    print("\n=== 无条件（全市场）右尾密度 ===", flush=True)
    for row in result["unconditional"]["by_year"]:
        print(f"  {row['year']}  z>2 {row['z>2']:.3%}  z>3 {row['z>3']:.3%}  "
              f"raw>10% {row['raw>10%']:.3%}  n={row['sessions']}", flush=True)
    print("\n=== 条件（模型 top 十分位）右尾密度 ===", flush=True)
    for row in result["conditional"]["by_year"]:
        tag = row["label"]
        print(f"  {tag:<18} z>2 {row['z>2']:.3%}  raw>10% {row['raw>10%']:.3%}  "
              f"age={row.get('median_age_days', float('nan')):.0f}d", flush=True)
    print("\n=== top 十分位的板块构成 ===", flush=True)
    for row in result["conditional"]["board_mix"]:
        print(f"  {row['year']}  " + "  ".join(f"{k}={v:.1%}" for k, v in row.items()
                                                if k != "year"), flush=True)
    print(f"\n[report] {args.report}", flush=True)


if __name__ == "__main__":
    main()
