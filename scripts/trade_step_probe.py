"""Zero-budget probe: replay existing h10 predictions under partial rebalancing.

The model, features, labels and evaluation folds are all fixed by the earlier
h10 experiment. Only the execution rule changes, so this never needs a training
run and never writes to any experiment ledger. It is a measurement, not an
experiment: nothing here is eligible to count as a research trial.

The script reports two things that must be read together:

1. The raw `trade_step` scan.
2. A matched-exposure control. Partial rebalancing keeps most of the account in
   cash (a name entering the book only moves half way to its target while a
   name leaving is sold outright), so its lower cost is mostly a smaller
   position, not a cheaper one. Comparing it against `trade_step=1.0` with a
   reduced `max_weight` holds capital deployment fixed and isolates the real
   execution effect.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import tomllib

from quant_stock.execution import simulate_portfolio
from quant_stock.research import research_panel

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "outputs" / "buffer_study" / "buffer0" / "experiments" / "lightgbm15_h10"
PROBE = ROOT / "outputs" / "trade_step_probe"

STEPS = [1.0, 0.5, 0.33, 0.25, 0.1]
# Controls chosen to land near the exposure each step produces, so the pair
# (step, max_weight) deploys comparable capital.
CONTROLS = [(0.5, 0.060), (0.33, 0.042), (0.25, 0.034), (0.1, 0.013)]


def _measure(panel, predictions, base, init, **overrides) -> dict:
    result = simulate_portfolio(panel, predictions, **{**base, **overrides})
    daily = result.daily_returns
    exposure = 1 - daily["cash"] / (init * daily["equity"])
    gross = float((1 + daily["gross_return"]).prod() - 1)
    net = float((1 + daily["net_return"]).prod() - 1)
    cost = float(daily["trading_cost"].sum())
    return {
        "exposure": float(exposure.mean()),
        "turnover": float(daily["turnover"].mean()),
        "turnover_per_exposure": float(daily["turnover"].sum() / exposure.sum()),
        "cost_sum": cost,
        "cost_per_exposure": float(cost / exposure.sum()),
        "gross": gross,
        "gross_per_exposure": float(gross / exposure.mean()),
        "net": net,
        "net_per_exposure": float(net / exposure.mean()),
        "mdd": float((daily["equity"] / daily["equity"].cummax() - 1).min()),
        "avg_holdings": float(daily["holdings"].mean()),
    }


def main() -> None:
    path = next(PREDICTIONS.glob("*/predictions.csv"))
    predictions = pd.read_csv(path)
    config = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    panel, _ = research_panel(config)
    cfg = config.get("research", {})
    init = float(cfg.get("initial_cash", 1_000_000))
    base = {
        "top_k": int(cfg.get("top_k", 10)),
        "rebalance_every": 10,
        "initial_cash": init,
        "max_weight": float(cfg.get("max_weight", .1)),
        "cost_bps": float(config.get("cost_bps", 10)),
        "slippage_bps": float(cfg.get("slippage_bps", 5)),
    }
    stress = {**base, "cost_bps": base["cost_bps"] * 2, "slippage_bps": base["slippage_bps"] * 2}

    print(f"[source] {path}", flush=True)
    print(f"[scope] 复用既有 h10 预测，只改执行规则；不写任何实验账本", flush=True)

    rows, controls = [], []
    for step in STEPS:
        measured = _measure(panel, predictions, base, init, trade_step=step)
        stressed = _measure(panel, predictions, stress, init, trade_step=step)
        rows.append({"trade_step": step, **measured, "stress_net": stressed["net"]})
        print(f"step={step:<5} 敞口={measured['exposure']:.3f} 换手={measured['turnover']:.4f} "
              f"成本={measured['cost_sum']:.3f} 毛利={measured['gross']:+.3f} 净={measured['net']:+.3f} "
              f"单位敞口毛利={measured['gross_per_exposure']:.4f}", flush=True)

    print("\n[对照] 满仓调仓但降低单只权重，使敞口与上一档对齐", flush=True)
    for step, weight in CONTROLS:
        measured = _measure(panel, predictions, base, init, trade_step=1.0, max_weight=weight)
        pair = next(row for row in rows if row["trade_step"] == step)
        controls.append({
            "trade_step": step, "max_weight": weight, **measured,
            "exposure_gap": measured["exposure"] - pair["exposure"],
            "net_gap": pair["net"] - measured["net"],
            "cost_gap": pair["cost_sum"] - measured["cost_sum"],
        })
        print(f"step={step:<5} max_w={weight:<6} 敞口={measured['exposure']:.3f} "
              f"净={measured['net']:+.3f} 成本={measured['cost_sum']:.3f} | "
              f"分批建仓净损失={pair['net'] - measured['net']:+.4f} "
              f"成本节省={pair['cost_sum'] - measured['cost_sum']:+.4f} "
              f"单位敞口毛利={measured['gross_per_exposure']:.4f} vs {pair['gross_per_exposure']:.4f}",
              flush=True)

    PROBE.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PROBE / "scan.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(controls).to_csv(PROBE / "control.csv", index=False, encoding="utf-8-sig")
    (PROBE / "scan.json").write_text(json.dumps({
        "generated_at": pd.Timestamp.now().isoformat(),
        "source_predictions": str(path),
        "note": "离线测量，未训练、未记账、不计入实验预算",
        "scan": rows,
        "matched_exposure_control": controls,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {PROBE / 'scan.csv'} / {PROBE / 'control.csv'}", flush=True)


if __name__ == "__main__":
    main()
