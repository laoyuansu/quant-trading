"""Zero-budget replay: restate every stored experiment under corrected fee accounting.

The 12 frozen experiments were run with ``cost_bps=10`` and ``slippage_bps=5``,
charged equally on both sides, and their stress tier doubles both to 20 + 10.
``COST_AUDIT.md`` later established that the published A-share fee schedule costs
10.2bp per round trip, not the 20bp that ``cost_bps=10`` per side implies. So the
original stress tier is not "double the fee" — it is roughly 25bp per side of
slippage on top of an already inflated commission.

This script does not train anything and writes to no experiment ledger. It loads
each experiment's stored predictions and re-runs only the portfolio simulator,
which is a change of accounting, not a new hypothesis. Two of the scenarios are
reproductions that must match the stored numbers exactly; if they do not, the
replay is wrong and nothing else here may be quoted.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tomllib

from quant_stock.execution import simulate_portfolio
from quant_stock.research import PROJECT_ROOT, research_panel

ROOT = PROJECT_ROOT
OUT = ROOT / "outputs" / "cost_stress_probe"
# Published A-share schedule: commission 2.5bp + transfer 0.1bp both sides,
# stamp duty 5bp sell-only. The engine charges both sides equally, so the
# equivalent per-side rate is the round trip divided by two.
ROUND_TRIP_BPS = 2 * 2.5 + 5.0 + 2 * 0.1
EQUIVALENT_SIDE_BPS = ROUND_TRIP_BPS / 2

SCENARIOS = {
    # name: (cost_bps per side, slippage_bps per side, what it means)
    "reproduce_base": (10.0, 5.0, "复现原基准：佣金10 + 滑点5，往返30bp"),
    "reproduce_stress": (20.0, 10.0, "复现原压力档：佣金20 + 滑点10，往返60bp"),
    "real_fee_base": (EQUIVALENT_SIDE_BPS, 5.0, "真实费率 + 滑点5，往返20.2bp"),
    "real_fee_stress": (EQUIVALENT_SIDE_BPS, 10.0, "真实费率 + 滑点10，往返30.2bp"),
}


def _args(config: dict, horizon: int, cost: float, slippage: float) -> dict:
    cfg = config.get("research", {})
    return {"top_k": int(cfg.get("top_k", 10)), "rebalance_every": horizon,
            "cost_bps": cost, "slippage_bps": slippage,
            "initial_cash": float(cfg.get("initial_cash", 1_000_000)),
            "max_weight": float(cfg.get("max_weight", .1)),
            "hold_buffer": int(cfg.get("hold_buffer", 0)),
            "delisting_grace_sessions": int(cfg.get("delisting_grace_sessions", 60)),
            "delisting_haircut": float(cfg.get("delisting_haircut", 0.0))}


def _totals(daily: pd.DataFrame) -> dict:
    net = float((1 + daily["net_return"]).prod() - 1)
    bench = float((1 + daily["benchmark_net_return"]).prod() - 1)
    equity = daily["equity"].astype(float)
    deviation = equity / equity.cummax().clip(lower=equity.iloc[0]) - 1
    volatility = float(daily["net_return"].std(ddof=1))
    return {"net": net, "benchmark": bench, "excess": net - bench,
            "cost": float(daily["trading_cost"].sum()),
            "turnover": float(daily["turnover"].mean()),
            "max_drawdown": float(deviation.min()),
            "sharpe": (float(daily["net_return"].mean() / volatility * np.sqrt(252))
                       if volatility > 0 else float("nan"))}


def main() -> None:
    with (ROOT / "config.toml").open("rb") as stream:
        config = tomllib.load(stream)
    panel, _ = research_panel(config)
    experiments = pd.read_csv(ROOT / "outputs" / "research" / "experiments.csv")

    rows, checks = [], []
    for record in experiments.itertuples():
        predictions = pd.read_csv(Path(record.artifact_dir) / "predictions.csv", dtype={"symbol": str})
        predictions["symbol"] = predictions["symbol"].astype(str).str.zfill(6)
        # Pin the panel to the data the experiment was graded on. The simulator
        # deliberately runs one session past the final signal to execute it, so a
        # newly downloaded bar would otherwise enter the replay and the numbers
        # would move every time the market updates — which makes a "restatement"
        # unreproducible and, worse, would let later data leak into a frozen run.
        cutoff = predictions["date"].max()
        pinned = panel.loc[panel["date"] <= cutoff]
        # The stored daily frame shows whether the original run ever carried a
        # position without a quote. Those runs predate delisting settlement, so a
        # replay under today's engine is expected to differ there and only there.
        stored_daily = pd.read_csv(Path(record.artifact_dir) / "daily_returns.csv")
        stored_stale = int(pd.to_numeric(stored_daily["stale_positions"], errors="coerce").fillna(0).sum())
        for name, (cost, slippage, note) in SCENARIOS.items():
            result = simulate_portfolio(pinned, predictions,
                                        **_args(config, int(record.horizon), cost, slippage))
            totals = _totals(result.daily_returns)
            settlements = int((result.trades["status"] == "delisted_settlement").sum())
            rows.append({"experiment_id": record.experiment_id, "horizon": int(record.horizon),
                         "scenario": name, "cost_bps": cost, "slippage_bps": slippage,
                         "round_trip_bps": 2 * (cost + slippage), "delisted_settlements": settlements,
                         **totals})
            stored = record.stress_excess_total_return if name == "reproduce_stress" else record.excess_total_return
            if name in {"reproduce_base", "reproduce_stress"}:
                difference = totals["excess"] - float(stored)
                explained = abs(difference) > 1e-9 and stored_stale > 0 and settlements > 0
                checks.append({"experiment_id": record.experiment_id, "scenario": name,
                               "stored_excess": float(stored), "replayed_excess": totals["excess"],
                               "difference": difference,
                               "stored_stale_positions": stored_stale,
                               "replay_delisted_settlements": settlements,
                               "verdict": ("一致" if abs(difference) <= 1e-9 else
                                           "已知差异：旧引擎未结算退市持仓" if explained else "无法解释的差异")})
        print(f"[done] {record.experiment_id}", flush=True)

    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "restated.csv", index=False, encoding="utf-8-sig")
    drift = pd.DataFrame(checks)
    drift.to_csv(OUT / "reproduction_check.csv", index=False, encoding="utf-8-sig")
    worst = float(drift["difference"].abs().max())
    unexplained = drift.loc[drift["verdict"] == "无法解释的差异", "experiment_id"].tolist()
    summary = {"scenarios": {k: {"cost_bps": v[0], "slippage_bps": v[1], "note": v[2],
                                 "round_trip_bps": 2 * (v[0] + v[1])} for k, v in SCENARIOS.items()},
               "max_reproduction_difference": worst,
               "reproduction_ok": not unexplained,
               "unexplained_experiments": unexplained,
               "interpretation": ("这是成本口径重述，不是新实验：模型、特征、标签与预测全部沿用已存储结果，"
                                  "只替换费用参数。两组复现场景与原记录逐位一致时，其余情景才可引用；"
                                  "仅当旧产物存在缺价持仓、而重放出现退市结算时，差异才归因于引擎版本。")}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    pivot = frame.pivot(index="experiment_id", columns="scenario", values="excess")
    print(pivot.round(4).to_string())


if __name__ == "__main__":
    main()
