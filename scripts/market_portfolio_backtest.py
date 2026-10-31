"""Zero-budget portfolio backtest of the market-wide ranking signal.

Why this exists
---------------
``market_training`` grades the whole-market signal by rank IC and says so in
every result file: ``"return_scope": "individual gross forward labels; no
portfolio return claim"``. A rank IC of 0.067 says the ordering has information;
it says nothing about what a portfolio holding the top of that ordering would
have earned after commission, stamp duty and slippage, nor how deep the worst
drawdown went. Those are the numbers a decision actually needs.

The frozen experiments in ``outputs/research`` answer that question for a
10-symbol universe. This one answers it for the market.

Why it costs no experiment budget
---------------------------------
Nothing is trained. The model, features and labels are the ones the completed
market run already produced; its out-of-sample predictions are on disk in
``evaluation_predictions.parquet`` (251 sessions x 5,222 securities for the
2026-10-29 run). This script re-runs only ``execution.simulate_portfolio`` over
those stored scores, which is a change of accounting, not a new hypothesis --
the same argument ``cost_stress_probe`` makes for its restatement.

Why the panel comes from ``data/market/bars``
---------------------------------------------
``simulate_portfolio`` reads ``open``, ``close`` and the ``raw_*`` quotes. The
market store carries those beside ``tradestatus`` and ``is_st``, which is
exactly the quote set the simulator trims to. It is also the store the market
run itself was trained from, so a backtest here cannot silently disagree with
its own predictions about what happened on a given session.

That store has no ``amount`` column. Nothing in the simulator asks for one, but
it is worth stating plainly because the paper ledger's VWAP measurement does --
see ``COST_AUDIT``-adjacent notes; this script makes no VWAP claim.

The ``is_st`` problem, stated rather than worked around
------------------------------------------------------
``execution._block_reason`` refuses to trade a row whose ``is_st`` is unknown
(``st_status_unknown``), and every historical row in ``data/market/bars`` has it
blank: ``backfill_sina`` labels only the newest session, deliberately, because
today's name is not a history. Run as-is against that store, the simulator
blocks 100% of orders and reports a flat +0.00% -- which is not a result, it is
a refusal.

Whole-market historical ST status is not reconstructable from what is on disk.
The inventory carries one name per security (today's), not a history; the Sina
factor file carries distributions, not risk warnings. ``data/raw`` does carry
``is_st`` through history but holds 67 securities, not 5,216.

So this script makes the assumption explicit and testable instead of silent:
``--is-st`` chooses the stance, and every output records which one produced it.

``unknown`` (default) fills only the blanks with 0.0, i.e. "assume not
risk-warned unless the source said so". The newest session keeps whatever the
backfill labelled, so today's real ST flags still block. This is the permissive
stance and it biases the result *upward*: a genuinely ST name is tradeable here
where the live pipeline would refuse it, and its limit band is modelled at 10%
rather than the pre-2026-07-06 5%. ``--is-st exclude-newest-flagged`` is the
conservative counterpart, dropping every security that is risk-warned today from
the whole window -- also wrong, in the other direction, because it removes names
that were clean for most of the history.

Neither is the truth. The truth needs a historical ST table this project does
not have. Run both; the gap between them is the uncertainty, and it is reported
rather than averaged away.

The panel is pinned to the last session with a prediction. The simulator
deliberately runs one session past the final signal to execute it; without the
pin a re-run after the market updates would grade a different window and the
numbers would drift.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tomllib

from quant_stock.execution import simulate_portfolio
from quant_stock.research import PROJECT_ROOT

ROOT = PROJECT_ROOT
MARKET = ROOT / "outputs" / "market" / "training"
BARS = ROOT / "data" / "market" / "bars"
OUT = ROOT / "outputs" / "market" / "portfolio_backtest"

#: Per-side rates, the same pair every frozen experiment was graded under, plus
#: the published A-share schedule as a floor. See ``cost_stress_probe``:
#: commission 2.5bp + transfer 0.1bp both sides, stamp duty 5bp sell-only, so a
#: round trip is 10.2bp and the engine's equal-both-sides 10+5 is conservative.
SCENARIOS = {
    "as_graded": (10.0, 5.0, "原评分口径：佣金10 + 滑点5，往返30bp"),
    "real_fee": (5.1, 5.0, "真实费率 + 滑点5：佣金5.1 + 滑点5，往返20.2bp"),
    "stress": (20.0, 10.0, "压力档：佣金20 + 滑点10，往返60bp"),
}

#: Rebalance cadences to compare. The model is trained per horizon, so the
#: cadence that matches its own label is the reference; the others show how much
#: of the result is the signal and how much is the holding period.
CADENCES = (5, 10, 20)


def load_panel(start: str, end: str) -> pd.DataFrame:
    """Every stored bar in the window, as the quote set the simulator needs."""
    frames = []
    for path in sorted(BARS.glob("*.parquet")):
        frame = pd.read_parquet(path)
        if frame.empty:
            continue
        frame = frame.loc[(frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))]
        if frame.empty:
            continue
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"data/market/bars 在 {start}–{end} 没有行情")
    panel = pd.concat(frames, ignore_index=True)
    panel["symbol"] = panel["security_id"].astype(str).str.split(":").str[-1].str.zfill(6)
    panel["date"] = pd.to_datetime(panel["date"])
    return panel.drop_duplicates(["date", "symbol"], keep="last").sort_values(["date", "symbol"]).reset_index(drop=True)


def resolve_is_st(panel: pd.DataFrame, stance: str) -> tuple[pd.DataFrame, dict]:
    """Fill the blank ``is_st`` history under a stated, recorded assumption.

    Returns the panel and a record of exactly how many rows moved and how many
    securities were dropped, so the assumption is auditable from the output
    rather than buried in a default argument.
    """
    panel = panel.copy()
    blank = int(panel["is_st"].isna().sum())
    flagged_today = panel.loc[panel["date"] == panel["date"].max(), "symbol"]
    flagged_today = set(flagged_today.loc[pd.to_numeric(
        panel.loc[panel["date"] == panel["date"].max(), "is_st"], errors="coerce").eq(1)])
    if stance == "unknown":
        panel["is_st"] = pd.to_numeric(panel["is_st"], errors="coerce").fillna(0.0)
        record = {"stance": stance, "rows_filled": blank, "securities_dropped": 0,
                  "note": "空白按 0 处理（未警示），最新行保留回补打上的真实标签"}
    elif stance == "exclude-newest-flagged":
        before = panel["symbol"].nunique()
        panel = panel.loc[~panel["symbol"].isin(flagged_today)].copy()
        panel["is_st"] = pd.to_numeric(panel["is_st"], errors="coerce").fillna(0.0)
        record = {"stance": stance, "rows_filled": blank,
                  "securities_dropped": int(before - panel["symbol"].nunique()),
                  "note": "整窗剔除当前处于风险警示的证券，其余空白按 0 处理"}
    else:
        raise ValueError(f"未知的 is_st 口径 {stance!r}")
    return panel, record


def equal_weight_benchmark(panel: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """The market's own equal-weight return, computed from the panel.

    ``simulate_portfolio`` builds its benchmark by running the same simulator
    over *every* scored name. At market breadth that is about 5,000 positions
    against a 1,000,000 cash book, so the per-name target is ~200 CNY while one
    A-share lot costs a few hundred to a few thousand — almost nothing clears
    the lot floor and the "benchmark" ends up 99% cash with a daily standard
    deviation of 0.0001. Measured: 340 trades instead of ~5,000, ending cash
    987,813 of 1,000,000.

    That is not a market return, so it cannot be the thing an excess return is
    measured against. This function computes the honest version: every security
    with a usable open on both ends of each session, equally weighted, no lot
    constraint and no cost. It is the return an investor could only have earned
    with fractional shares, which is exactly why it is a benchmark and not a
    strategy.
    """
    quotes = panel.loc[panel["date"].isin(dates), ["date", "symbol", "raw_open", "tradestatus", "is_st"]]
    quotes = quotes.loc[quotes["tradestatus"].eq(1)].copy()
    quotes["raw_open"] = pd.to_numeric(quotes["raw_open"], errors="coerce")
    quotes = quotes.loc[quotes["raw_open"] > 0]
    wide = quotes.pivot_table(index="date", columns="symbol", values="raw_open", aggfunc="last")
    wide = wide.reindex(dates).ffill(limit=5)
    returns = wide.pct_change(fill_method=None)
    return returns.mean(axis=1).fillna(0.0)


def totals(daily: pd.DataFrame, benchmark: pd.Series) -> dict:
    net = float((1 + daily["net_return"]).prod() - 1)
    aligned = daily.copy()
    aligned["bench"] = benchmark.reindex(pd.DatetimeIndex(aligned["date"])).fillna(0.0).to_numpy()
    benchmark_total = float((1 + aligned["bench"]).prod() - 1)
    equity = daily["equity"].astype(float)
    peak = equity.cummax().clip(lower=equity.iloc[0])
    deviation = equity / peak - 1
    volatility = float(daily["net_return"].std(ddof=1))
    daily_excess = aligned["net_return"] - aligned["bench"]
    excess_vol = float(daily_excess.std(ddof=1))
    return {
        "sessions": int(len(daily)),
        "net_total_return": net,
        "benchmark_total_return": benchmark_total,
        "excess_total_return": net - benchmark_total,
        "max_drawdown": float(deviation.min()),
        "sharpe": (float(daily["net_return"].mean() / volatility * np.sqrt(252))
                   if volatility > 0 else float("nan")),
        "excess_sharpe": (float(daily_excess.mean() / excess_vol * np.sqrt(252))
                          if excess_vol > 0 else float("nan")),
        "annualised_net": (float((1 + net) ** (252 / len(daily)) - 1) if len(daily) else float("nan")),
        "total_cost": float(daily["trading_cost"].sum()),
        "mean_turnover": float(daily["turnover"].mean()),
        "positive_session_share": float((daily_excess > 0).mean()),
    }


def quarterly(daily: pd.DataFrame, benchmark: pd.Series) -> pd.DataFrame:
    frame = daily.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["bench"] = benchmark.reindex(pd.DatetimeIndex(frame["date"])).fillna(0.0).to_numpy()
    frame["quarter"] = frame["date"].dt.to_period("Q")
    rows = []
    for quarter, group in frame.groupby("quarter"):
        net = float((1 + group["net_return"]).prod() - 1)
        bench = float((1 + group["bench"]).prod() - 1)
        rows.append({"quarter": str(quarter), "net": net, "benchmark": bench, "excess": net - bench})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None,
                        help="data fingerprint of the market run (default: the newest with predictions)")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-fraction", type=float, default=None,
                        help="use a fraction of the ranked market instead of --top-k")
    parser.add_argument("--max-weight", type=float, default=0.05)
    parser.add_argument("--is-st", dest="is_st", default="unknown",
                        choices=["unknown", "exclude-newest-flagged"],
                        help="how to treat the blank is_st history (see the module docstring)")
    parser.add_argument("--skip-top", type=int, default=0,
                        help="drop each session's N highest-scored names before selecting")
    parser.add_argument("--report", default=str(OUT / "backtest.json"))
    args = parser.parse_args()

    with (ROOT / "config.toml").open("rb") as stream:
        config = tomllib.load(stream)
    research_cfg = config.get("research", {})

    run_dir = MARKET / "runs" / args.run if args.run else max(
        (path for path in (MARKET / "runs").iterdir() if (path / f"h{args.horizon}" / "evaluation_predictions.parquet").exists()),
        key=lambda path: (path / f"h{args.horizon}" / "evaluation_predictions.parquet").stat().st_mtime)
    predictions_path = run_dir / f"h{args.horizon}" / "evaluation_predictions.parquet"
    if not predictions_path.exists():
        raise FileNotFoundError(f"{predictions_path} 不存在；该周期没有已完成的样本外预测")
    predictions = pd.read_parquet(predictions_path, columns=["date", "symbol", "score", "horizon"])
    predictions["date"] = pd.to_datetime(predictions["date"])
    predictions["symbol"] = predictions["symbol"].astype(str).str.split(":").str[-1].str.zfill(6)
    predictions = predictions.dropna(subset=["score"]).drop_duplicates(["date", "symbol"], keep="last")

    # Skipping the top N is expressed by removing rows, not by changing the
    # simulator: ``simulate_portfolio`` sorts what it is given and takes the
    # head, so withholding the top of the ranking is exactly equivalent and
    # leaves the fingerprinted execution module untouched.
    skip_record = None
    if args.skip_top > 0:
        before = len(predictions)
        ordered = predictions.sort_values(["date", "score"], ascending=[True, False])
        rank_within_day = ordered.groupby("date").cumcount()
        predictions = ordered.loc[rank_within_day >= args.skip_top].reset_index(drop=True)
        skip_record = {"skip_top_per_session": args.skip_top,
                       "rows_before": int(before), "rows_after": int(len(predictions))}
        if predictions.empty:
            raise SystemExit(f"每个交易日都只有 ≤{args.skip_top} 个分数，跳过之后无剩余")

    cutoff = predictions["date"].max()
    panel = load_panel(str(predictions["date"].min().date()), str(cutoff.date()))
    # The simulator steps one session past the final signal to execute it; keep
    # that session but nothing after it, so the window is fixed by the data the
    # model was graded on rather than by whenever this script happens to run.
    later = panel.loc[panel["date"] > cutoff, "date"]
    if len(later):
        panel = panel.loc[panel["date"] <= later.min()]

    panel, is_st_record = resolve_is_st(panel, args.is_st)
    print(f"[panel] {panel['symbol'].nunique()} securities, {panel['date'].nunique()} sessions, "
          f"{panel['date'].min().date()} – {panel['date'].max().date()}", flush=True)
    print(f"[is_st] {is_st_record['note']}; filled {is_st_record['rows_filled']:,} rows, "
          f"dropped {is_st_record['securities_dropped']} securities", flush=True)
    print(f"[signal] {len(predictions):,} stored scores over {predictions['date'].nunique()} sessions", flush=True)

    base = {
        "max_weight": args.max_weight,
        "initial_cash": float(research_cfg.get("initial_cash", 1_000_000)),
        "hold_buffer": int(research_cfg.get("hold_buffer", 0)),
        "delisting_grace_sessions": int(research_cfg.get("delisting_grace_sessions", 60)),
        "delisting_haircut": float(research_cfg.get("delisting_haircut", 0.0)),
    }
    if args.top_fraction is not None:
        base["top_fraction"] = args.top_fraction
    else:
        base["top_k"] = args.top_k

    benchmark_series = {}
    rows, curves = [], {}
    for cadence in CADENCES:
        for name, (cost, slippage, note) in SCENARIOS.items():
            result = simulate_portfolio(panel, predictions, rebalance_every=cadence,
                                        cost_bps=cost, slippage_bps=slippage, **base)
            session_dates = pd.DatetimeIndex(pd.to_datetime(result.daily_returns["date"]))
            if cadence not in benchmark_series:
                benchmark_series[cadence] = equal_weight_benchmark(panel, session_dates)
            summary = totals(result.daily_returns, benchmark_series[cadence])
            summary.update({"cadence": cadence, "scenario": name, "cost_bps": cost,
                            "slippage_bps": slippage, "round_trip_bps": 2 * (cost + slippage),
                            "positions": args.top_k if args.top_fraction is None else None,
                            "top_fraction": args.top_fraction, "note": note,
                            "delisted_settlements": int((result.trades["status"] == "delisted_settlement").sum())})
            rows.append(summary)
            key = f"c{cadence}_{name}"
            curve = result.daily_returns[["date", "equity", "net_return", "turnover", "trading_cost"]].copy()
            curve["oracle_benchmark"] = result.daily_returns["benchmark_net_return"].to_numpy()
            curve["equal_weight"] = benchmark_series[cadence].reindex(session_dates).fillna(0.0).to_numpy()
            curves[key] = curve.assign(key=key)
            print(f"[done] cadence={cadence} {name}: net {summary['net_total_return']:+.2%} "
                  f"bench {summary['benchmark_total_return']:+.2%} "
                  f"excess {summary['excess_total_return']:+.2%} "
                  f"MDD {summary['max_drawdown']:.2%}", flush=True)

    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "backtest.csv", index=False, encoding="utf-8-sig")
    pd.concat(curves.values(), ignore_index=True).to_parquet(OUT / "equity_curves.parquet", index=False)

    reference = frame.loc[(frame["cadence"] == 5) & (frame["scenario"] == "as_graded")].iloc[0]
    quarterly(curves["c5_as_graded"], benchmark_series[5]).to_csv(
        OUT / "quarterly_as_graded.csv", index=False, encoding="utf-8-sig")

    report = {
        "run": run_dir.name, "horizon": args.horizon,
        "signal_sessions": int(predictions["date"].nunique()),
        "signal_date_start": str(predictions["date"].min().date()),
        "signal_date_end": str(cutoff.date()),
        "panel_securities": int(panel["symbol"].nunique()),
        "position_rule": (f"top {args.top_fraction:.0%} of ranked market" if args.top_fraction is not None
                          else f"top {args.top_k} ranked"),
        "max_weight": args.max_weight,
        "is_st": is_st_record,
        "skip": skip_record,
        "scenarios": {k: {"cost_bps": v[0], "slippage_bps": v[1], "note": v[2]} for k, v in SCENARIOS.items()},
        "reference": {key: (float(value) if isinstance(value, (int, float, np.floating)) else value)
                      for key, value in reference.to_dict().items()},
        "interpretation": (
            "这是把已完成的样本外排序转成组合口径，不是新实验：模型、特征、标签和预测全部沿用已存储结果，"
            "只替换组合规则与费用参数，不写实验账本。基准是同一面板、同一调仓节奏下的等权全市场（simulate_portfolio 内置）。"
            "结论只对这 251 个样本外交易日成立；样本外起点 2025-09-30 之前的一切都不在本表里。"),
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("reference",)}, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
