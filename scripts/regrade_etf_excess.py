"""Recompute the ETF track's compounded excess from stored artifacts. Trains nothing.

Why this exists
---------------
``etf_research.run`` used to compute ``compounded_excess`` by compounding
quarterly *differences* of strategy and benchmark returns::

    (1 + quarters["excess"]).prod() - 1     # wrong

That is not a return. A strategy flat in a quarter where its benchmark gained
29.7% was recorded as -29.7%, when the account had fallen behind by 22.9% of the
benchmark's end value. Compounding a difference drifts from the ratio by roughly
the benchmark's own growth, so the error is one-sided: it understates every
winning run and exaggerates every losing one. Measured on the 366 stored
artifacts it flipped the sign of 44.

The correct quantity is the ratio of the two growth factors, which telescopes
across quarters to ``(1 + S_total) / (1 + B_total) - 1`` — the same number
``performance_metrics`` already stores as ``excess_total_return_net``, computed
by a completely different route. Both are available in every artifact, so the
correction needs no retraining and no experiment budget.

What this writes
----------------
``outputs/etf/regrade/corrected_experiments.csv`` — every ETF experiment (six-fund
and pool) with the stored figure, the corrected figure, and the discrepancy.
``outputs/etf/regrade/pool_verdict_corrected.json`` — the stopping rule applied to
the corrected numbers.

Stored artifacts are left untouched. They are the record of what was reported,
and rewriting them in place would erase the evidence of the error.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quant_stock.data import PROJECT_ROOT as ROOT  # noqa: E402
from quant_stock.etf import ETF_RAW_DIR  # noqa: E402
from quant_stock.etf_research import compounded_excess  # noqa: E402

OUT = ROOT / "outputs" / "etf" / "regrade"


def artifacts() -> list[Path]:
    """Every experiment directory that stored a result, in both tracks."""
    found = []
    for pattern in ("outputs/etf/[0-9]*/experiments/*/*", "outputs/etf/pool/*/experiments/*/*"):
        found.extend(sorted(ROOT.glob(pattern)))
    return [path for path in found if (path / "result.json").exists()]


def regrade() -> pd.DataFrame:
    rows = []
    for path in artifacts():
        parts = path.relative_to(ROOT).parts
        track = "pool" if parts[2] == "pool" else "six_fund"
        symbol = parts[3] if track == "pool" else parts[2]
        experiment = parts[5] if track == "pool" else parts[4]
        result = json.loads((path / "result.json").read_text(encoding="utf-8"))
        quarters_path = path / "quarters.csv"
        daily_path = path / "daily_returns.csv"
        if not quarters_path.exists() or not daily_path.exists():
            continue
        quarters = pd.read_csv(quarters_path, encoding="utf-8-sig")
        daily = pd.read_csv(daily_path, encoding="utf-8-sig")
        corrected = compounded_excess(quarters)
        # Independent route: the daily series' own totals.
        strategy_total = float((1 + daily["net_return"]).prod() - 1)
        benchmark_total = float((1 + daily["benchmark_net_return"]).prod() - 1)
        from_daily = (1 + strategy_total) / (1 + benchmark_total) - 1
        stored_from_metrics = result.get("excess_total_return_net")
        rows.append({
            "track": track,
            "symbol": symbol,
            "experiment_id": experiment,
            "stored_compounded_excess": result.get("compounded_excess"),
            "corrected_compounded_excess": corrected,
            "from_daily_totals": from_daily,
            "stored_excess_total_return_net": stored_from_metrics,
            "discrepancy": (None if corrected is None or result.get("compounded_excess") is None
                            else corrected - result["compounded_excess"]),
            "stored_gate": (result.get("gate") or {}).get("status"),
            "strategy_sharpe_no_risk_free": result.get("strategy_sharpe_no_risk_free"),
            "strategy_total_return_net": result.get("strategy_total_return_net"),
            "benchmark_total_return_net": result.get("benchmark_total_return_net"),
            "rank_ic": result.get("rank_ic"),
            "fold_count": result.get("fold_count"),
            "positive_quarters": result.get("positive_quarters"),
            "strategy_max_drawdown_net": result.get("strategy_max_drawdown_net"),
            "stress_excess_total_return": result.get("stress_excess_total_return"),
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    for column in ("corrected_compounded_excess", "from_daily_totals",
                   "stored_excess_total_return_net"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table["matches_daily_route"] = (
        (table["corrected_compounded_excess"] - table["from_daily_totals"]).abs() < 1e-9)
    return table


def gate_on(table: pd.DataFrame) -> pd.Series:
    """The frozen ETF gate, applied to a corrected row.

    Identical thresholds to ``etf_research.GATE``; written out here so the
    regrade cannot quietly inherit a future change to that dict.
    """
    return ((table["stored_excess_total_return_net"] > 0)
            & (table["rank_ic"] > 0)
            & (table["strategy_sharpe_no_risk_free"] > 0)
            & (table["strategy_max_drawdown_net"] >= -0.40)
            & (table["stress_excess_total_return"] > 0)
            & (table["positive_quarters"] > 0.5)
            & (table["fold_count"] >= 8))


def clusters(symbols: list[str], as_of: str | None = None) -> dict:
    """Effective independent directions among these funds' daily returns.

    ``as_of`` truncates every series to the same last session before aligning.
    Without it the alignment silently deletes whole funds: one fund gaining a
    fresh bar (a data refresh touches only the names that report first) leaves
    every other fund with a NaN on that date, and ``dropna(axis=1, how="any")``
    then removes them entirely. That is not a hypothetical — on 2026-10-28 the
    BSE/ETF refresh extended 510300 and 513050 by one bar, the 26 passing funds
    collapsed to 2, and the reported 2.303 became 1.465. Truncating first keeps
    the instrument set the analysis was defined on.
    """
    prices = {}
    for symbol in symbols:
        path = ETF_RAW_DIR / f"{symbol}_daily.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
            series = pd.to_numeric(frame.set_index("date")["close"], errors="coerce")
            if as_of is not None:
                series = series.loc[:pd.Timestamp(as_of)]
            prices[symbol] = series.pct_change()
    matrix = pd.DataFrame(prices).dropna(how="all").dropna(axis=1, how="any")
    if matrix.shape[1] < 2:
        return {"instruments": int(matrix.shape[1]),
                "effective": float(matrix.shape[1])}
    values = np.linalg.eigvalsh(matrix.corr().to_numpy())[::-1]
    values = values[values > 0]
    return {"instruments": int(matrix.shape[1]),
            "effective": float(values.sum() ** 2 / (values ** 2).sum())}


def artifact_as_of(rows: pd.DataFrame | None = None) -> pd.Timestamp | None:
    """The last session every stored experiment actually covers.

    The analyses below compare funds against each other, so they need one common
    last session. Deriving it from the *artifacts* — not from whatever the
    downloader appended today — is what makes the published numbers stable: the
    raw files gain a bar for whichever funds report first, and read on an
    untruncated window that would silently demote yesterday's answer to noise.

    All 366 stored ``daily_returns.csv`` end on 2026-10-27; the raw ETF files are
    mixed (117 funds on 10-27, six on 10-28). The minimum of the artifact maxima
    is the honest cut-off: it is a fact about the record, not about the clock.
    """
    if rows is not None and "data_as_of" in rows.columns:
        value = pd.to_datetime(rows["data_as_of"], errors="coerce").min()
        if pd.notna(value):
            return value
    latest = []
    for path in artifacts():
        daily = path / "daily_returns.csv"
        if daily.exists():
            frame = pd.read_csv(daily, encoding="utf-8-sig", usecols=["date"])
            latest.append(pd.to_datetime(frame["date"], errors="coerce").max())
    latest = [item for item in latest if pd.notna(item)]
    return min(latest) if latest else None


def failed_experiments() -> int:
    """Pool experiments that produced no result at all.

    Six ``etf_lightgbm15_h10`` runs died with ``MemoryError`` inside lightgbm's
    ``model_to_string``. They are counted in the denominator rather than dropped:
    the stopping rule's denominator is the set of experiments that were planned
    and attempted, and quietly shrinking it is exactly how a pass rate gets
    inflated. They can never pass, so including them is the conservative choice.
    """
    return sum(1 for path in (ROOT / "outputs" / "etf" / "pool").glob("*/experiments/*/*")
               if (path / "failure.json").exists() and not (path / "result.json").exists())


def pool_verdict(pool: pd.DataFrame, draws: int = 2000, seed: int = 0) -> dict:
    """The pre-registered stopping rule, applied to corrected excess."""
    if pool.empty:
        return {"verdict": "no_data"}
    total = len(pool)
    both = pool[(pool["strategy_sharpe_no_risk_free"] > 0)
                & (pool["corrected_compounded_excess"] > 0)
                & (pool["fold_count"] >= 12)
                & (pool["rank_ic"] > 0)]
    excess_only = pool[pool["corrected_compounded_excess"] > 0]
    passer_symbols = sorted(both["symbol"].unique())
    # Every cluster figure and the null share one cut-off, or they are not
    # comparable: the null matrix and the observed matrix must be built from the
    # same dates, which is exactly what the 2026-10-28 refresh broke.
    cut_off = artifact_as_of(pool)
    full = clusters(sorted(pool["symbol"].unique()), as_of=cut_off)
    passer_clusters = clusters(passer_symbols, as_of=cut_off) if len(passer_symbols) >= 2 else {
        "instruments": len(passer_symbols), "effective": float(len(passer_symbols))}

    # Null: how concentrated is a random draw of the same number of instruments?
    universe = sorted(pool["symbol"].unique())
    prices = {}
    for symbol in universe:
        path = ETF_RAW_DIR / f"{symbol}_daily.parquet"
        if not path.exists():
            continue
        series = pd.to_numeric(pd.read_parquet(path).set_index("date")["close"],
                               errors="coerce")
        if cut_off is not None:
            series = series.loc[:cut_off]
        prices[symbol] = series.pct_change()
    matrix = pd.DataFrame(prices).dropna(how="all").dropna(axis=1, how="any")
    if matrix.shape[1] < len(passer_symbols):
        # Without the cut-off this is what a refresh produces: every fund that
        # did not report today gets deleted by the alignment, the universe
        # collapses below the sample size, and ``rng.choice`` would raise a bare
        # numpy ValueError. Name the cause instead of leaking the symptom.
        raise RuntimeError(
            f"对齐后只剩 {matrix.shape[1]} 只基金，少于通过者的 "
            f"{len(passer_symbols)} 只；analysis_as_of="
            f"{None if cut_off is None else pd.Timestamp(cut_off).date()}，"
            "检查原始行情是否覆盖到该日期")
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(draws):
        pick = rng.choice(matrix.columns, size=len(passer_symbols), replace=False)
        values = np.linalg.eigvalsh(matrix[pick].corr().to_numpy())[::-1]
        values = values[values > 0]
        null.append(values.sum() ** 2 / (values ** 2).sum())
    null = np.array(null)

    failures = failed_experiments()
    attempts = total + failures
    share_both = len(both) / total
    share_excess = len(excess_only) / total
    # The stopping rule's denominator. Every verdict here is unchanged under
    # either denominator — the threshold is 10% and the pass rate is 16.7% — but
    # both are recorded so a reader can check that the choice does not decide it.
    share_both_attempts = len(both) / attempts
    share_excess_attempts = len(excess_only) / attempts
    if full["effective"] < 3:
        verdict, reason = "C_no_verdict", "全池有效独立簇 < 3"
    elif share_both > 0.10 and passer_clusters["effective"] < 3:
        verdict = "C_no_verdict"
        reason = (f"占比 {share_both:.1%} 超过 10%，但通过者只来自 "
                  f"{passer_clusters['effective']:.2f} 个有效独立簇（< 3）")
    elif share_both > 0.10:
        verdict, reason = "A_success", f"同时满足四项条件的实验组占比 {share_both:.1%}"
    else:
        verdict, reason = "B_failed", f"夏普与复利超额同时为正的比例 {share_both:.1%}"
    return {
        "experiments_with_results": int(total),
        "experiments_failed": failures,
        "experiments_attempted": int(attempts),
        "share_both_positive_of_attempted": share_both_attempts,
        "share_excess_positive_of_attempted": share_excess_attempts,
        "experiments": int(attempts),
        "instruments": int(pool["symbol"].nunique()),
        "count_both_positive": int(len(both)),
        "share_both_positive": share_both,
        "count_excess_positive": int(len(excess_only)),
        "share_excess_positive": share_excess,
        "median_excess_of_passers": float(both["corrected_compounded_excess"].median())
        if len(both) else None,
        "passing_instruments": passer_symbols,
        "passer_clusters": passer_clusters,
        "pool_clusters": full,
        "analysis_as_of": None if cut_off is None else str(pd.Timestamp(cut_off).date()),
        "null_draws": draws,
        "null_median": float(np.median(null)),
        "null_p05": float(np.percentile(null, 5)),
        "null_p95": float(np.percentile(null, 95)),
        "passer_percentile": float((null < passer_clusters["effective"]).mean()),
        "verdict": verdict,
        "reason": reason,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    table = regrade()
    if table.empty:
        print("没有找到任何 ETF 实验产物", flush=True)
        return 1
    table.to_csv(OUT / "corrected_experiments.csv", index=False, encoding="utf-8-sig")

    print(f"artifact 总数 {len(table)}", flush=True)
    print(f"修正值与日收益独立算出的值一致：{bool(table['matches_daily_route'].all())}", flush=True)
    mismatched = int((table["corrected_compounded_excess"]
                      * table["stored_compounded_excess"] < 0).sum())
    print(f"符号被旧定义反转的组数：{mismatched}", flush=True)

    for track, frame in table.groupby("track"):
        stored = int((frame["stored_compounded_excess"] > 0).sum())
        corrected = int((frame["corrected_compounded_excess"] > 0).sum())
        print(f"[{track}] {len(frame)} 组；复利超额 > 0：旧 {stored} → 新 {corrected}",
              flush=True)

    six = table[table["track"] == "six_fund"].copy()
    six["gate_corrected"] = gate_on(six)
    print(f"\n六标的门禁：旧记录通过 {int((six['stored_gate'] == 'passed').sum())} 组，"
          f"修正后 {int(six['gate_corrected'].sum())} 组", flush=True)
    passed = six[six["gate_corrected"]]
    if len(passed):
        print(passed[["symbol", "experiment_id", "corrected_compounded_excess",
                      "strategy_sharpe_no_risk_free"]].to_string(index=False), flush=True)

    pool = table[table["track"] == "pool"].copy()
    verdict = pool_verdict(pool)
    (OUT / "pool_verdict_corrected.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n判定所用数据截止日：{verdict.get('analysis_as_of')}", flush=True)
    print("\n扩池判定（修正口径）：", flush=True)
    print(json.dumps(verdict, ensure_ascii=False, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
