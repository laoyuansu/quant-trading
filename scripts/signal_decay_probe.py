"""Zero-budget diagnostic: how fast does an h10 score lose its predictive power?

The existing lightgbm15_h10 predictions are reused as-is. For each signal date we
measure the cross-sectional rank IC of the SAME score against forward returns
measured over windows starting at k sessions after the signal, for k = 0..10.
k=0 reproduces the familiar h10 number; k=10 asks what the score still knows
about the following ten sessions.

This is a measurement on stored predictions. It trains nothing, writes no
experiment ledger and consumes no experiment budget.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tomllib

from quant_stock.features import build_labels, market_calendar
from quant_stock.research import research_panel

ROOT = Path(__file__).resolve().parents[1]
H10 = ROOT / "outputs" / "research" / "experiments" / "lightgbm15_h10"
OUT = ROOT / "outputs" / "signal_decay"
WINDOW = 10          # every forward return is measured over this many sessions
MAX_DELAY = 10       # how far past the signal date to keep testing
BUCKETS = 5


def _forward_returns(panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Open-to-open return over `horizon` sessions, for every (date, symbol).

    Built from the same exact-calendar logic as the training labels, but with the
    entry shifted by k sessions so the same score can be scored at several lags.
    """
    dates = market_calendar(panel)
    source = panel.copy()
    source["date"] = pd.to_datetime(source["date"])
    source["symbol"] = source["symbol"].astype(str).str.zfill(6)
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
        out = {"date": dates, "symbol": symbol}
        for lag in range(MAX_DELAY + 1):
            entry = opening.shift(-(lag + 1))
            exit_ = opening.shift(-(lag + 1 + horizon))
            valid = tradable.shift(-(lag + 1), fill_value=False) & tradable.shift(-(lag + 1 + horizon), fill_value=False)
            out[f"fwd_{lag}"] = (exit_ / entry - 1).where(valid).to_numpy()
        pieces.append(pd.DataFrame(out))
    return pd.concat(pieces, ignore_index=True)


def _rank_ic(frame: pd.DataFrame, score: str, target: str) -> pd.Series:
    def one(group):
        if len(group) < 5 or group[score].nunique() < 2 or group[target].nunique() < 2:
            return np.nan
        return group[score].rank().corr(group[target].rank())
    return frame.groupby("date").apply(one, include_groups=False)


def _bucket_spread(frame: pd.DataFrame, score: str, target: str) -> pd.Series:
    """Mean top-bucket minus bottom-bucket forward return, per date."""
    def one(group):
        if len(group) < BUCKETS * 2 or group[score].nunique() < BUCKETS:
            return np.nan
        ranked = group[score].rank(method="first")
        bucket = pd.qcut(ranked, BUCKETS, labels=False)
        means = group.groupby(bucket)[target].mean()
        return means.iloc[-1] - means.iloc[0]
    return frame.groupby("date").apply(one, include_groups=False)


def main() -> None:
    path = next(H10.glob("*/predictions.csv"))
    predictions = pd.read_csv(path)
    config = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    panel, _ = research_panel(config)

    print(f"[source] {path}", flush=True)
    print("[scope] 复用既有 h10 预测，只测量同分数的领先期预测力；不训练、不记账", flush=True)

    forward = _forward_returns(panel, WINDOW)
    predictions["symbol"] = predictions["symbol"].astype(str).str.zfill(6)
    predictions["date"] = pd.to_datetime(predictions["date"])
    merged = predictions.merge(forward, on=["date", "symbol"], how="left", validate="one_to_one")

    # k=0 must reproduce the stored h10 evaluation, otherwise the harness is wrong.
    stored_ic = float(merged.loc[:, ["date", "score", "next_return"]].dropna().groupby("date").apply(
        lambda g: g["score"].rank().corr(g["next_return"].rank()) if len(g) >= 5 else np.nan,
        include_groups=False).mean())

    rows = []
    for lag in range(MAX_DELAY + 1):
        target = f"fwd_{lag}"
        data = merged.dropna(subset=["score", target])
        ic = _rank_ic(data, "score", target).dropna()
        spread = _bucket_spread(data, "score", target).dropna()
        rows.append({
            "delay_sessions": lag,
            "window": f"{lag+1}->{lag+1+WINDOW}",
            "rank_ic_mean": float(ic.mean()),
            "rank_ic_median": float(ic.median()),
            "rank_ic_positive_share": float((ic > 0).mean()),
            "rank_ic_t": float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))) if len(ic) > 2 and ic.std(ddof=1) > 0 else np.nan,
            "top_minus_bottom": float(spread.mean()),
            "dates": int(len(ic)),
            "observations": int(len(data)),
        })
        current = rows[-1]
        print(f"delay={lag:>2} 窗口={current['window']:<8} RankIC={current['rank_ic_mean']:+.4f} "
              f"(t={current['rank_ic_t']:+.1f}) 正IC占比={current['rank_ic_positive_share']:.1%} "
              f"多空价差={current['top_minus_bottom']:+.4f}", flush=True)

    table = pd.DataFrame(rows)
    print(f"\n[check] 存储口径 h10 的 Rank IC = {stored_ic:+.6f}；本探针 delay=0 为 "
          f"{table.iloc[0]['rank_ic_mean']:+.6f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "decay.csv", index=False, encoding="utf-8-sig")
    (OUT / "decay.json").write_text(json.dumps({
        "generated_at": pd.Timestamp.now().isoformat(),
        "source_predictions": str(path),
        "note": "离线测量，未训练、未记账、不计入实验预算",
        "window_sessions": WINDOW,
        "stored_h10_rank_ic": stored_ic,
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {OUT / 'decay.csv'}", flush=True)


if __name__ == "__main__":
    main()
