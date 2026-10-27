"""Zero-budget estimate of the real round-trip trading cost of this strategy.

Three fee components are known from published A-share schedules; the fourth
(market impact / slippage) is not observable from daily bars, so it is measured
as the residual that the strategy can absorb before its excess return vanishes.

The execution engine charges ``cost_bps`` symmetrically on both sides, so the
one-sided stamp duty is folded into an equivalent per-side rate. This is stated
explicitly rather than hidden, because it makes the fee side slightly
conservative on buys and slightly generous on sells.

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
OUT = ROOT / "outputs" / "cost_audit"

# Published A-share schedules, expressed in basis points of traded notional.
# commission: typical retail 万2.5, charged both sides (minimum 5 CNY per order)
# stamp duty: 万5, charged on SELLS ONLY (reduced from 万10 in August 2023)
# transfer fee: 万0.1, charged both sides
COMMISSION_BPS = 2.5
STAMP_DUTY_BPS = 5.0
TRANSFER_FEE_BPS = 0.1

# Equivalent per-side rate for an engine that charges both sides equally:
# round trip = 2*commission + 1*stamp + 2*transfer
ROUND_TRIP_BPS = 2 * COMMISSION_BPS + STAMP_DUTY_BPS + 2 * TRANSFER_FEE_BPS
EQUIVALENT_SIDE_BPS = ROUND_TRIP_BPS / 2

SLIPPAGE_GRID = [0, 2, 4, 5, 6, 8, 10, 12, 14, 15, 16, 18, 20, 21, 22, 25, 30]


def main() -> None:
    path = next(H10.glob("*/predictions.csv"))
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
    }

    print(f"[source] {path}", flush=True)
    print("[scope] 复用既有 h10 预测，只替换成本假设；不训练、不记账", flush=True)
    print(f"\n费率假设（占总成交额 bp）:", flush=True)
    print(f"  佣金      {COMMISSION_BPS:.1f} 双边（万2.5，单笔最低 5 元）", flush=True)
    print(f"  印花税    {STAMP_DUTY_BPS:.1f} 仅卖出（万5）", flush=True)
    print(f"  过户费    {TRANSFER_FEE_BPS:.1f} 双边（万0.1）", flush=True)
    print(f"  往返合计  {ROUND_TRIP_BPS:.1f} bp；引擎双边等收，单边等效 {EQUIVALENT_SIDE_BPS:.1f} bp\n", flush=True)

    # --- actual order sizes and participation ---------------------------------
    matched = simulate_portfolio(panel, predictions, **base, cost_bps=EQUIVALENT_SIDE_BPS, slippage_bps=0.0)
    filled = matched.trades.loc[matched.trades["status"] == "filled"].copy()
    filled["notional"] = filled["quantity"] * filled["price"]
    fees = {
        "notional": float(filled["notional"].sum()),
        "commission": float(filled["notional"].sum() * COMMISSION_BPS / 10_000),
        "stamp_duty": float(filled.loc[filled["side"] == "sell", "notional"].sum() * STAMP_DUTY_BPS / 10_000),
        "transfer_fee": float(filled["notional"].sum() * TRANSFER_FEE_BPS / 10_000),
    }
    fees["total"] = fees["commission"] + fees["stamp_duty"] + fees["transfer_fee"]
    fees["effective_bps"] = fees["total"] / fees["notional"] * 10_000

    liquidity = {}
    for file in (ROOT / "data" / "raw").glob("*_daily.parquet"):
        frame = pd.read_parquet(file, columns=["symbol", "date", "amount"])
        frame = frame.loc[frame["date"] >= predictions["date"].min()].dropna(subset=["amount"])
        if len(frame):
            liquidity[str(frame["symbol"].iloc[0]).zfill(6)] = float(frame["amount"].median())
    filled["adv"] = filled["symbol"].astype(str).str.zfill(6).map(liquidity)
    filled["participation"] = filled["notional"] / filled["adv"]

    print("=== 实际订单规模 ===", flush=True)
    print(f"成交笔数 {len(filled)}；名义成交额 {fees['notional']/1e6:.1f}M", flush=True)
    print(f"单笔名义额 中位 {filled['notional'].median():,.0f} 元，p95 {filled['notional'].quantile(.95):,.0f} 元", flush=True)
    print(f"占个股日均成交额(ADV) 中位 {filled['participation'].median():.4%}，"
          f"p95 {filled['participation'].quantile(.95):.4%}，最大 {filled['participation'].max():.4%}", flush=True)
    print(f"\n总费用 {fees['total']:,.0f} 元 = {fees['effective_bps']:.2f} bp of 成交额", flush=True)
    print(f"  其中佣金 {fees['commission']:,.0f} / 印花税 {fees['stamp_duty']:,.0f} / 过户费 {fees['transfer_fee']:,.0f}", flush=True)

    # --- slippage grid ---------------------------------------------------------
    print("\n=== 滑点扫描（费率固定为真实值）===", flush=True)
    rows = []
    for slippage in SLIPPAGE_GRID:
        result = simulate_portfolio(panel, predictions, **base, cost_bps=EQUIVALENT_SIDE_BPS,
                                    slippage_bps=float(slippage))
        daily = result.daily_returns
        net = float((1 + daily["net_return"]).prod() - 1)
        bench = float((1 + daily["benchmark_net_return"]).prod() - 1)
        round_trip = 2 * (EQUIVALENT_SIDE_BPS + slippage)
        rows.append({
            "slippage_bps": slippage,
            "round_trip_bps": round_trip,
            "net": net,
            "benchmark": bench,
            "excess": net - bench,
            "mdd": float((daily["equity"] / daily["equity"].cummax() - 1).min()),
        })
        print(f"滑点={slippage:>2}bp 往返={round_trip:>5.1f}bp 净={net:+.3f} 超额={net-bench:+.3f}", flush=True)

    table = pd.DataFrame(rows)
    positive = table.loc[table["excess"] > 0, "round_trip_bps"]
    negative = table.loc[table["excess"] <= 0, "round_trip_bps"]
    last_pass = float(positive.max()) if len(positive) else float("nan")
    first_fail = float(negative.min()) if len(negative) else float("nan")
    headroom = (last_pass - ROUND_TRIP_BPS) / 2
    print(f"\n[结论] 盈亏平衡在往返 {last_pass:.0f}~{first_fail:.0f} bp 之间；"
          f"已知费率 {ROUND_TRIP_BPS:.1f} bp，可承受的额外滑点约 {headroom:.1f} bp/边", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "slippage.csv", index=False, encoding="utf-8-sig")
    (OUT / "cost.json").write_text(json.dumps({
        "generated_at": pd.Timestamp.now().isoformat(),
        "source_predictions": str(path),
        "note": "离线测量，未训练、未记账、不计入实验预算",
        "fee_schedule_bps": {
            "commission": COMMISSION_BPS, "stamp_duty_sell_only": STAMP_DUTY_BPS,
            "transfer_fee": TRANSFER_FEE_BPS, "round_trip": ROUND_TRIP_BPS,
            "equivalent_per_side": EQUIVALENT_SIDE_BPS,
        },
        "orders": {
            "filled": int(len(filled)),
            "notional": fees["notional"],
            "median_notional": float(filled["notional"].median()),
            "median_participation": float(filled["participation"].median()),
            "p95_participation": float(filled["participation"].quantile(.95)),
            "max_participation": float(filled["participation"].max()),
        },
        "fees": fees,
        "slippage_scan": rows,
        "last_profitable_round_trip_bps": last_pass,
        "first_unprofitable_round_trip_bps": first_fail,
        "slippage_headroom_bps_per_side": headroom,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {OUT}", flush=True)


if __name__ == "__main__":
    main()
