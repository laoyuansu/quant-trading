"""Isolated hold-buffer study: three h10 runs, production artifacts untouched.

The production ledger already holds 15 started experiments; this study adds
exactly three and writes everything to its own output directory so the phase-one
results and the 24-experiment budget ledger are never rewritten.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import tomllib

from quant_stock.research import OUTPUT, read_json, run_research, write_json

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs" / "buffer_study"
PRODUCTION_LEDGER = OUTPUT / "experiment_ledger.jsonl"
BUDGET = 24

# top_k is 10, so a buffer of 1 holds a name ranked 11th and 2 holds 12th.
VARIANTS = [
    ("buffer0", 0, "对照组：无排名缓冲"),
    ("buffer1", 1, "排名缓冲 1 位（相当于持仓数的 10%）"),
    ("buffer2", 2, "排名缓冲 2 位（相当于持仓数的 20%）"),
]


def production_started() -> int:
    if not PRODUCTION_LEDGER.exists():
        return 0
    rows = [json.loads(line) for line in PRODUCTION_LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum(row.get("event") == "started" for row in rows)


def main() -> None:
    base = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    started = production_started()
    print(f"[budget] 生产账本已用 {started}/{BUDGET}，本次申请 {len(VARIANTS)} 组", flush=True)
    if started + len(VARIANTS) > BUDGET:
        raise SystemExit(f"预算不足：{started}+{len(VARIANTS)} 超过 {BUDGET}，研究停止，不写入任何实验。")
    STUDY.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, buffer, note in VARIANTS:
        config = {**base, "research": {**base.get("research", {}), "hold_buffer": buffer}}
        output = STUDY / name
        if (output / "summary.json").exists():
            print(f"[cache] {name} 已完成，跳过重复训练", flush=True)
            summary = read_json(output / "summary.json")
        else:
            print(f"[run] {name} hold_buffer={buffer}", flush=True)
            summary = run_research(config, output_dir=output, only=["lightgbm15_h10"])
        choice = summary.get("selected_by_horizon", {}).get("10", {})
        gate = choice.get("gate", {})
        rows.append({
            "variant": name, "hold_buffer": buffer, "note": note,
            "experiment": choice.get("experiment_id"),
            "total_return": choice.get("strategy_total_return_net"),
            "benchmark_return": choice.get("benchmark_total_return_net"),
            "excess": choice.get("excess_total_return"),
            "stress_excess": choice.get("stress_excess_total_return"),
            "max_drawdown": choice.get("strategy_max_drawdown_net"),
            "sharpe": choice.get("strategy_sharpe_no_risk_free"),
            "rank_ic": choice.get("rank_ic"),
            "turnover": choice.get("mean_daily_turnover"),
            "avg_cost": choice.get("mean_daily_trading_cost"),
            "buffer_retained": choice.get("buffer_retained_orders"),
            "delisted_settlements": choice.get("delisted_settlements"),
            "unsettled": choice.get("unsettled_valuation_count"),
            "bench_unsettled": choice.get("benchmark_unsettled_valuation_count"),
            "gate": gate.get("status"),
            "gate_reasons": gate.get("reasons"),
        })
    table = pd.DataFrame(rows)
    table.to_csv(STUDY / "comparison.csv", index=False, encoding="utf-8-sig")
    write_json(STUDY / "comparison.json", {
        "generated_at": pd.Timestamp.now().isoformat(),
        "production_started_before": started,
        "study_experiments": len(VARIANTS),
        "production_budget_after": started + len(VARIANTS),
        "scope": "仅 h10；独立账本与目录，未改写一期 12 组产物",
        "variants": rows,
    })
    print(table.to_string(index=False), flush=True)
    print(f"\n[budget] 完成后累计 {started + len(VARIANTS)}/{BUDGET}", flush=True)


if __name__ == "__main__":
    main()
