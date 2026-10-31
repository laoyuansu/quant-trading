"""Basket return by holding width, year by year, from the cached replay scores.

Round 5's point is that the model's top *decile* (about 500 names) never
degraded -- only the narrowest holdings did. That claim is only legible as a
curve: the same scores, the same days, varying only how many names you hold.
``top_diagnosis.py`` reports the decile and a few widths; this fills in the
whole curve so a table or a chart can be drawn without hand-computing anything.

``target`` in the cache is already the cross-sectionally demeaned forward
return (``build_labels`` demeans), so the mean over a basket *is* its excess
return versus the equal-weighted market. No further adjustment.

Writes ``basket_by_year.json`` and prints a width x year table with t-statistics
computed on the per-session series (not on the pooled rows: pooling would treat
overlapping 5-day windows as independent and inflate t).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SCORES = Path("outputs/market/top_diagnosis/scores")
# Distinct from ``basket_by_year.json`` (written by the diagnosis run, whose
# schema is one row per year). Different shape, different file, so neither can
# silently break a reader of the other.
OUT = Path("outputs/market/top_diagnosis/basket_curve.json")

WIDTHS = [10, 20, 30, 50, 100, 200, 500, 1000]


def yearly(frame: pd.DataFrame, year: str) -> list[dict]:
    rows = []
    # One pass over sessions, collecting each width's daily mean. Every width
    # reads the same sorted frame, so the widths are strictly nested and any
    # non-monotonicity in the curve is real rather than a sampling artefact.
    daily: dict[int, list[float]] = {w: [] for w in WIDTHS}
    daily["decile"] = []
    daily["median"] = []

    for _, day in frame.groupby("date", observed=True):
        day = day.dropna(subset=["score", "target"])
        if len(day) < 100:
            continue
        ranked = day.sort_values("score", ascending=False)
        for width in WIDTHS:
            if len(ranked) >= width:
                daily[width].append(float(ranked["target"].head(width).mean()))
        decile = max(1, len(ranked) // 10)
        daily["decile"].append(float(ranked["target"].head(decile).mean()))
        daily["median"].append(float(ranked["target"].head(decile).median()))

    for width in WIDTHS + ["decile", "median"]:
        series = pd.Series(daily[width], dtype="float64").dropna()
        if series.empty:
            continue
        n = len(series)
        se = series.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        rows.append({
            "year": year,
            "width": str(width),
            "mean": float(series.mean()),
            "t": float(series.mean() / se) if se and se > 0 else float("nan"),
            "sessions": int(n),
        })
    return rows


def main() -> None:
    rows: list[dict] = []
    for path in sorted(SCORES.glob("*.parquet")):
        frame = pd.read_parquet(path)
        rows.extend(yearly(frame, path.stem[:4]))

    table = pd.DataFrame(rows)
    wide = table.pivot(index="width", columns="year", values="mean")
    wide = wide.reindex([str(w) for w in WIDTHS] + ["decile", "median"])
    tstat = table.pivot(index="width", columns="year", values="t").reindex(wide.index)

    print("=== 按持仓宽度的 5 日超额收益（每日算篮子均值再对交易日平均）===")
    print((wide * 100).to_string(float_format=lambda x: f"{x:+.3f}%"))
    print("\n=== 同一格的 t 值 ===")
    print(tstat.to_string(float_format=lambda x: f"{x:+.2f}"))

    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[written] {OUT}")


if __name__ == "__main__":
    main()
