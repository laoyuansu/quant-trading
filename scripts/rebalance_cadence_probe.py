"""Zero-budget probe: does the 10-session cadence have an exploitable optimum?

Three questions, all answered by replaying the SAME stored h10 predictions:

1. Does a slower rebalance interval help? A single run per interval is not
   evidence, because the result depends heavily on which session the schedule
   happens to start on. Each interval is therefore run at every phase offset, so
   the phase noise can be separated from a real effect.
2. Is the holding count already at its optimum?
3. At what round-trip cost does the strategy stop beating its benchmark?

Nothing is trained, no ledger is written, no experiment budget is spent.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import tomllib

from quant_stock.execution import simulate_portfolio
from quant_stock.research import research_panel

ROOT = Path(__file__).resolve().parents[1]
H10 = ROOT / "outputs" / "research" / "experiments" / "lightgbm15_h10"
OUT = ROOT / "outputs" / "signal_decay"
CADENCES = [10, 15, 20]
HOLDING_COUNTS = [5, 8, 10, 15, 20, 30]
ROUND_TRIP_BPS = [0, 15, 30, 45, 60, 50, 52, 54]


def _summarise(daily: pd.DataFrame, init: float) -> dict:
    net = float((1 + daily["net_return"]).prod() - 1)
    bench = float((1 + daily["benchmark_net_return"]).prod() - 1)
    exposure = 1 - daily["cash"] / (init * daily["equity"])
    equity = daily["equity"]
    # Drawdown is measured against the running peak, and the first session counts
    # as a peak so a loss on day one is not silently dropped.
    deviation = equity / equity.cummax().clip(lower=equity.iloc[0]) - 1
    return {
        "exposure": float(exposure.mean()),
        "mean_turnover": float(daily["turnover"].mean()),
        "cost_sum": float(daily["trading_cost"].sum()),
        "gross": float((1 + daily["gross_return"]).prod() - 1),
        "net": net,
        "benchmark": bench,
        "excess": net - bench,
        "mdd": float(deviation.min()),
        "sharpe": float(daily["net_return"].mean() / daily["net_return"].std(ddof=1) * (252 ** .5))
        if daily["net_return"].std(ddof=1) > 0 else float("nan"),
    }


def main() -> None:
    path = next(H10.glob("*/predictions.csv"))
    predictions = pd.read_csv(path)
    config = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    panel, _ = research_panel(config)
    cfg = config.get("research", {})
    init = float(cfg.get("initial_cash", 1_000_000))
    base = {
        "top_k": int(cfg.get("top_k", 10)),
        # simulate_portfolio defaults to a 5-session cadence; leaving it out here
        # silently changed the comparison basis for the size and cost scans.
        "rebalance_every": 10,
        "initial_cash": init,
        "max_weight": float(cfg.get("max_weight", .1)),
        "cost_bps": float(config.get("cost_bps", 10)),
        "slippage_bps": float(cfg.get("slippage_bps", 5)),
    }
    stress = {**base, "cost_bps": base["cost_bps"] * 2, "slippage_bps": base["slippage_bps"] * 2}
    dates = sorted(pd.to_datetime(predictions["date"]).unique())

    print(f"[source] {path}", flush=True)
    print("[scope] 复用既有 h10 预测，只改调仓间隔/持仓数/成本假设；不训练、不记账", flush=True)

    # --- 1. rebalance interval, with phase offsets ------------------------------
    print("\n=== 调仓间隔：单次结果 vs 全部相位 ===", flush=True)
    cadence_rows, phase_rows = [], []
    for cadence in CADENCES:
        single = simulate_portfolio(panel, predictions, **{**base, "rebalance_every": cadence})
        stressed = simulate_portfolio(panel, predictions, **{**stress, "rebalance_every": cadence})
        summary = _summarise(single.daily_returns, init)
        summary["rebalance_every"] = cadence
        summary["stress_excess"] = _summarise(stressed.daily_returns, init)["excess"]
        cadence_rows.append(summary)

        excess, stress_excess = [], []
        for offset in range(cadence):
            subset = predictions[pd.to_datetime(predictions["date"]).isin(dates[offset:])]
            plain = simulate_portfolio(panel, subset, **{**base, "rebalance_every": cadence})
            heavy = simulate_portfolio(panel, subset, **{**stress, "rebalance_every": cadence})
            excess.append(_summarise(plain.daily_returns, init)["excess"])
            stress_excess.append(_summarise(heavy.daily_returns, init)["excess"])
        phase_rows.append({
            "rebalance_every": cadence,
            "offset0_excess": summary["excess"],
            "offset0_stress_excess": summary["stress_excess"],
            "excess_mean": float(pd.Series(excess).mean()),
            "excess_median": float(pd.Series(excess).median()),
            "excess_sd": float(pd.Series(excess).std(ddof=1)),
            "excess_positive": int(sum(1 for value in excess if value > 0)),
            "stress_excess_mean": float(pd.Series(stress_excess).mean()),
            "stress_excess_median": float(pd.Series(stress_excess).median()),
            "stress_excess_sd": float(pd.Series(stress_excess).std(ddof=1)),
            "stress_excess_min": float(min(stress_excess)),
            "stress_excess_max": float(max(stress_excess)),
            "stress_excess_positive": int(sum(1 for value in stress_excess if value > 0)),
            "phases": cadence,
        })
        current = phase_rows[-1]
        print(f"间隔={cadence:>2}日 offset0超额={current['offset0_excess']:+.3f} "
              f"offset0压力超额={current['offset0_stress_excess']:+.3f} | "
              f"{cadence}个相位 压力超额 均值={current['stress_excess_mean']:+.3f} "
              f"标准差={current['stress_excess_sd']:.3f} "
              f"区间=[{current['stress_excess_min']:+.3f},{current['stress_excess_max']:+.3f}] "
              f"为正={current['stress_excess_positive']}/{cadence}", flush=True)

    # --- 2. holding count ------------------------------------------------------
    print("\n=== 持仓只数（等权满仓）===", flush=True)
    size_rows = []
    for count in HOLDING_COUNTS:
        weights = {**base, "top_k": count, "max_weight": min(1.0, 1.0 / count)}
        plain = simulate_portfolio(panel, predictions, **weights)
        heavy = simulate_portfolio(panel, predictions, **{**weights, "cost_bps": base["cost_bps"] * 2,
                                                        "slippage_bps": base["slippage_bps"] * 2})
        summary = _summarise(plain.daily_returns, init)
        summary["top_k"] = count
        summary["stress_excess"] = _summarise(heavy.daily_returns, init)["excess"]
        size_rows.append(summary)
        print(f"top_k={count:>2} 换手={summary['mean_turnover']:.4f} 成本={summary['cost_sum']:.3f} "
              f"毛利={summary['gross']:+.3f} 净={summary['net']:+.3f} 超额={summary['excess']:+.3f} "
              f"压力超额={summary['stress_excess']:+.3f} 回撤={summary['mdd']:.3f}", flush=True)

    # --- 3. cost sensitivity ---------------------------------------------------
    print("\n=== 成本敏感度（往返 bp → 超额）===", flush=True)
    cost_rows = []
    for round_trip in ROUND_TRIP_BPS:
        single_side = round_trip / 2
        priced = {**base, "cost_bps": single_side * 2 / 3, "slippage_bps": single_side / 3}
        summary = _summarise(simulate_portfolio(panel, predictions, **priced).daily_returns, init)
        summary["round_trip_bps"] = round_trip
        cost_rows.append(summary)
        print(f"往返={round_trip:>3}bp 净={summary['net']:+.3f} 超额={summary['excess']:+.3f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cadence_rows).to_csv(OUT / "cadence.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(phase_rows).to_csv(OUT / "cadence_phases.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(size_rows).to_csv(OUT / "holdings.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cost_rows).to_csv(OUT / "cost.csv", index=False, encoding="utf-8-sig")
    (OUT / "cadence.json").write_text(json.dumps({
        "generated_at": pd.Timestamp.now().isoformat(),
        "source_predictions": str(path),
        "note": "离线测量，未训练、未记账、不计入实验预算",
        "cadence": cadence_rows,
        "phases": phase_rows,
        "holdings": size_rows,
        "cost": cost_rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {OUT}", flush=True)


if __name__ == "__main__":
    main()
