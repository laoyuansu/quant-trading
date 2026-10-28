"""Run the frozen six-experiment plan across a de-duplicated ETF pool.

The selection of instruments and the stopping rule were both written down
before this script was first run (``reports/ETF_POOL_STOP_CRITERIA.md``). The
point of keeping them in a file rather than in a conversation is that the
reader can check, afterwards, that neither moved because a result looked bad.

What this adds over ``etf_research.run``: nothing about the model. Same
features, same three model families, same two horizons, same thresholds. Only
the instrument list is wider, which is the whole hypothesis under test — that
six correlated funds could not resolve an effect that a broad pool can.

Outputs are deliberately exhaustive rather than summarised per instrument: the
per-instrument best is exactly the statistic that misled the previous round.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from quant_stock.data import PROJECT_ROOT
from quant_stock.etf import ETF_RAW_DIR
from quant_stock.etf_research import OUTPUT as ETF_OUTPUT
from quant_stock.etf_research import run

POOL_OUTPUT = ETF_OUTPUT / "pool"


def _one(symbol: str) -> dict:
    """Train the frozen plan on one fund; never raise, always return a record."""
    try:
        # The pool study is bounded by its own pre-registered stopping rule,
        # not by the six-fund track's caps, which would forbid it entirely.
        summary = run(symbol, output_dir=POOL_OUTPUT, enforce_track_limits=False)
        best = summary["metrics"]
        return {"symbol": symbol, "name": summary.get("name"), "status": "completed",
                "selected": summary["selected_experiment"], "gate": summary["gate"]["status"],
                "rows": summary.get("rows")}
    except Exception as exc:  # noqa: BLE001 - a pool run must survive one bad fund
        return {"symbol": symbol, "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1200:]}


def collect() -> pd.DataFrame:
    """Every experiment of every instrument, not the per-instrument winner."""
    rows = []
    for path in sorted(POOL_OUTPUT.glob("*/experiments.csv")):
        frame = pd.read_csv(path, dtype=str)
        frame["symbol"] = path.parent.name
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    data = pd.concat(rows, ignore_index=True)
    for column in ("strategy_total_return_net", "benchmark_total_return_net",
                   "excess_total_return", "compounded_excess", "worst_quarter_excess",
                   "rank_ic", "strategy_sharpe_no_risk_free", "strategy_max_drawdown_net",
                   "positive_quarters", "fold_count"):
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    # Derive the geometric excess from the two total-return columns rather than
    # trusting the stored ``compounded_excess``. That stored figure was computed
    # by compounding quarterly *differences*, which is not a return and flipped
    # its sign on 44 of 366 artifacts; the totals were never wrong. Judging from
    # the derived column means the verdict cannot silently reuse a derived
    # number whose definition has since been corrected.
    if {"strategy_total_return_net", "benchmark_total_return_net"}.issubset(data.columns):
        data["excess_geometric"] = ((1 + data["strategy_total_return_net"])
                                    / (1 + data["benchmark_total_return_net"]) - 1)
    return data


def effective_clusters(returns: pd.DataFrame) -> dict:
    """How many independent directions the pool really offers.

    Same eigenvalue method as the six-fund round, where six instruments turned
    out to be 1.6. Reported before any pass rate, because a wide pool that is
    really two trades is not a wide test.
    """
    clean = returns.dropna(how="all").dropna(axis=1, how="any")
    if clean.shape[1] < 2:
        return {"instruments": int(clean.shape[1]), "effective": float(clean.shape[1])}
    correlation = clean.corr().to_numpy()
    values = np.linalg.eigvalsh(correlation)[::-1]
    values = values[values > 0]
    effective = float(values.sum() ** 2 / (values ** 2).sum())
    return {"instruments": int(clean.shape[1]), "effective": effective,
            "top_eigenvalues": [round(float(v), 4) for v in values[:8]]}


def excess_column(table: pd.DataFrame) -> str:
    """The compounded-excess column to judge on.

    ``excess_geometric`` (derived from the totals) when present, else the stored
    ``compounded_excess``. Tests and stored tables built before the definition
    was corrected carry only the stored column, so this keeps them readable
    while every fresh pool run uses the derived one.
    """
    if "excess_geometric" in table.columns:
        return "excess_geometric"
    return "compounded_excess"


def judge(table: pd.DataFrame, clusters: dict, passers: dict | None = None) -> dict:
    """Apply the stopping rule exactly as written, in that file's own terms.

    ``passers`` is the cluster count restricted to the instruments that actually
    passed. The rule's condition A has two necessary halves — the 10% share and
    "these 10% must not sit in one cluster" — and an earlier version of this
    function only tested the first. That was a hole in my own rule, and the
    first pool run walked straight through it: 22 passers that looked wide but
    resolved to 2.3 independent directions. Passing ``None`` therefore fails
    safe rather than waving the check through.
    """
    if table.empty:
        return {"verdict": "no_data", "reason": "没有任何实验产物"}
    column = excess_column(table)
    both = table[(table["strategy_sharpe_no_risk_free"] > 0)
                 & (table[column] > 0)
                 & (table["fold_count"] >= 12)
                 & (table["rank_ic"] > 0)]
    excess_only = table[table[column] > 0]
    share_both = len(both) / len(table)
    share_excess = len(excess_only) / len(table)
    median_both = float(both[column].median()) if len(both) else float("nan")
    verdict = {
        "experiments": int(len(table)), "instruments": int(table["symbol"].nunique()),
        "share_both_positive": share_both, "share_excess_positive": share_excess,
        "count_both_positive": int(len(both)),
        "passing_instruments": int(both["symbol"].nunique()) if len(both) else 0,
        "median_compounded_excess_of_passers": median_both,
        "median_sharpe_all": float(table["strategy_sharpe_no_risk_free"].median()),
        "clusters": clusters, "passer_clusters": passers,
    }
    if clusters.get("effective", 0) < 3:
        verdict.update(verdict="C_no_verdict",
                       reason=f"有效独立簇 {clusters.get('effective', 0):.2f} < 3，扩池没有产生可判定证据")
    elif share_both > 0.10 and len(both) and passers is None:
        verdict.update(verdict="C_no_verdict",
                       reason="超过 10% 门槛，但未计算通过者的独立簇数，条件 A 的第二半无法核实")
    elif (share_both > 0.10 and len(both)
          and passers.get("effective", 0) < 3):
        # The passers exist but they are not independent observations of the
        # hypothesis. Not success, and not failure either: the pool answered the
        # wrong question by handing back several views of one or two trades.
        verdict.update(verdict="C_no_verdict",
                       reason=(f"占比 {share_both:.1%} 超过 10%，但通过者只来自 "
                               f"{passers.get('effective', 0):.2f} 个有效独立簇（< 3），"
                               f"不是互相独立的证据"))
    elif share_both > 0.10 and len(both):
        # Strictly greater, not ≥. Exactly 3 in 30 is 10.0% and would pass a ≥
        # test on the nose; with a denominator this small the boundary is not a
        # real distinction, so the rule requires a clear margin. Written down
        # before the pool run, and pinned by a test.
        verdict.update(verdict="A_success",
                       reason=f"同时满足四项条件的实验组占比 {share_both:.1%}，超过 10% 门槛")
    else:
        verdict.update(verdict="B_failed",
                       reason=f"夏普与复利超额同时为正的比例 {share_both:.1%}，未超过 10% 门槛")
    if verdict["verdict"] == "B_failed" and share_excess < 0.20:
        verdict["reason"] += f"；放宽到只看复利超额仍仅 {share_excess:.1%} < 20%"
    elif verdict["verdict"] == "B_failed" and not np.isnan(median_both) and median_both < 0:
        verdict["reason"] += f"；通过者的复利超额中位数为负（{median_both:.2%}）"
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default=str(ETF_OUTPUT / "pool_selected.json"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    symbols = json.loads(Path(args.pool).read_text(encoding="utf-8"))["symbols"]
    if args.limit:
        symbols = symbols[:args.limit]
    print(f"标的数 {len(symbols)}，并行 {args.workers}", flush=True)

    if not args.report_only:
        done, failed = [], []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_one, s): s for s in symbols}
            for i, future in enumerate(as_completed(futures), 1):
                record = future.result()
                (done if record["status"] == "completed" else failed).append(record)
                print(f"[{i}/{len(symbols)}] {record['symbol']} {record['status']}", flush=True)
        (POOL_OUTPUT / "run_log.json").parent.mkdir(parents=True, exist_ok=True)
        (POOL_OUTPUT / "run_log.json").write_text(
            json.dumps({"done": done, "failed": failed}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"完成 {len(done)}，失败 {len(failed)}", flush=True)

    table = collect()
    if table.empty:
        print("没有产物", flush=True)
        return 1
    table.to_csv(POOL_OUTPUT / "all_experiments.csv", index=False, encoding="utf-8-sig")

    prices = {}
    for symbol in sorted(table["symbol"].unique()):
        path = ETF_RAW_DIR / f"{symbol}_daily.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
            series = pd.to_numeric(frame.set_index("date")["close"], errors="coerce").pct_change()
            prices[symbol] = series
    matrix = pd.DataFrame(prices)
    clusters = effective_clusters(matrix) if prices else {"effective": 0}

    column = excess_column(table)
    both = table[(table["strategy_sharpe_no_risk_free"] > 0)
                 & (table[column] > 0)
                 & (table["fold_count"] >= 12) & (table["rank_ic"] > 0)]
    passer_symbols = [s for s in sorted(both["symbol"].unique()) if s in matrix]
    passers = (effective_clusters(matrix[passer_symbols])
               if len(passer_symbols) >= 2 else {"effective": float(len(passer_symbols))})
    verdict = judge(table, clusters, passers)
    (POOL_OUTPUT / "verdict.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
