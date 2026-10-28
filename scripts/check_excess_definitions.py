"""The five numbers that can all be called "excess", and why only one is right.

There is a family of plausible-looking ways to answer "how much did the strategy
beat its benchmark by", and they disagree by tens of percentage points — enough
to flip the sign. This script computes all of them for the experiment that
exposed the bug, so the disagreement is a fact someone can re-run rather than a
claim in a report.

Run it when the excess definition is in doubt, or after touching
``compounded_excess`` or ``performance_metrics``:

    python scripts/check_excess_definitions.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quant_stock.data import PROJECT_ROOT as ROOT  # noqa: E402
from quant_stock.etf_research import compounded_excess  # noqa: E402

OUT = ROOT / "outputs" / "etf" / "regrade"


def definitions(daily: pd.DataFrame, quarters: pd.DataFrame) -> dict[str, float]:
    """Every candidate definition, computed from one experiment's artifacts."""
    strategy, benchmark = daily["net_return"], daily["benchmark_net_return"]
    total_return = float((1 + strategy).prod() - 1)
    benchmark_total = float((1 + benchmark).prod() - 1)
    daily_excess = strategy - benchmark
    return {
        # The right one: ratio of the two growth factors.
        "geometric": (1 + total_return) / (1 + benchmark_total) - 1,
        # A return difference, not a compounded one. Honest but not comparable
        # across benchmarks with different growth.
        "arithmetic": total_return - benchmark_total,
        # Ignores compounding entirely; roughly the sum of per-period edges.
        "daily_sum": float(daily_excess.sum()),
        # Compounding a *difference* — the same mistake as the stored figure,
        # one level down. Not a return either.
        "daily_compounded": float((1 + daily_excess).prod() - 1),
        # What the project reported, and the reason this file exists.
        "quarterly_compounded": float((1 + quarters["excess"]).prod() - 1),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for result in sorted(ROOT.glob("outputs/etf/[0-9]*/experiments/*/*/result.json")):
        directory = result.parent
        daily_path, quarter_path = directory / "daily_returns.csv", directory / "quarters.csv"
        if not daily_path.exists() or not quarter_path.exists():
            continue
        parts = result.relative_to(ROOT).parts
        daily = pd.read_csv(daily_path, encoding="utf-8-sig")
        quarters = pd.read_csv(quarter_path, encoding="utf-8-sig")
        values = definitions(daily, quarters)
        rows.append({"symbol": parts[2], "experiment_id": parts[4], **values,
                     "geometric_from_quarters": compounded_excess(quarters)})
    table = pd.DataFrame(rows)
    if table.empty:
        print("没有找到六标的实验产物", flush=True)
        return 1
    table.to_csv(OUT / "excess_definitions.csv", index=False, encoding="utf-8-sig")

    signs = {column: int((table[column] > 0).sum())
             for column in ("geometric", "arithmetic", "daily_sum",
                            "daily_compounded", "quarterly_compounded")}
    print(f"六标的 {len(table)} 组实验，各口径下复利超额 > 0 的组数：", flush=True)
    for column, count in signs.items():
        print(f"  {column:22s} {count:>3} / {len(table)}", flush=True)

    flipped = int(((table["geometric"] > 0) & (table["quarterly_compounded"] < 0)).sum())
    opposite = int(((table["geometric"] < 0) & (table["quarterly_compounded"] > 0)).sum())
    print(f"\n正负号被旧口径反转：{flipped} 组（正确为正被写成负），"
          f"反向 {opposite} 组", flush=True)
    spread = (table["geometric"] - table["quarterly_compounded"]).abs()
    print(f"两种口径的最大差距：{float(spread.max()):.4f}", flush=True)
    print(f"季度比值与日收益比值一致性："
          f"{bool((table['geometric'] - table['geometric_from_quarters']).abs().max() < 1e-12)}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
