"""Conservative next-open cash/share simulation with an equally costed baseline.

This is a daily-bar research simulator, not a full exchange matching engine.
Corporate actions use adjusted/raw close ratios as synthetic reinvestment shares;
rights issues, delisting recovery and cash-dividend tax accounting remain limits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import market_calendar


@dataclass
class PortfolioResult:
    daily_returns: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict


def _limit_pct(symbol: str, date: pd.Timestamp, is_st: bool) -> float:
    # Applicable to seasoned shares only: feature warm-up excludes IPO days.
    # Board/date-specific exceptions still require an exchange rules database.
    if symbol.startswith(("688", "689")):
        return 0.20
    if symbol.startswith(("300", "301")) and date >= pd.Timestamp("2020-08-24"):
        return 0.20
    if symbol.startswith(("4", "8", "92")):
        return 0.30
    # Both exchanges' 2026 revised rules took effect on 2026-07-06.
    # Main-board risk-warning shares moved from 5% to 10% then.
    # Official sources are documented in reports/SOURCES.md.
    return 0.05 if is_st and date < pd.Timestamp("2026-07-06") else 0.10


def _lot_size(symbol: str) -> int:
    # Using multiples of 200 for STAR is deliberately stricter than its allowed
    # increments, while avoiding a 100-share initial buy there.
    return 200 if symbol.startswith(("688", "689")) else 100


def _positive(value) -> bool:
    try:
        return bool(np.isfinite(float(value)) and float(value) > 0)
    except (TypeError, ValueError):
        return False


def _block_reason(row: dict | None, symbol: str, date: pd.Timestamp, side: str) -> str | None:
    if row is None:
        return "missing_bar"
    if "tradestatus" not in row or pd.isna(row["tradestatus"]):
        return "status_unknown"
    if float(row["tradestatus"]) != 1:
        return "suspended"
    if not _positive(row.get("raw_open")):
        return "raw_price_missing"
    if not _positive(row.get("raw_preclose")):
        return "preclose_missing"
    if pd.isna(row.get("is_st", np.nan)):
        return "st_status_unknown"
    if side == "buy" and bool(float(row.get("is_st", 0))):
        return "risk_warning"
    limit = _limit_pct(symbol, date, bool(float(row.get("is_st", 0))))
    price = float(row["raw_open"])
    previous = float(row["raw_preclose"])
    # Tick rounding tolerance conservatively blocks a price within one tick of
    # a limit. We do not inspect the rest of today's high/low to decide fills.
    if side == "buy" and price >= previous * (1 + limit) - 0.011:
        return "limit_up"
    if side == "sell" and price <= previous * (1 - limit) + 0.011:
        return "limit_down"
    return None


def performance_metrics(daily_returns: pd.DataFrame) -> dict:
    if daily_returns.empty:
        return {"out_of_sample_sessions": 0}
    net = daily_returns["net_return"].astype(float)
    equity = (1 + net).cumprod()
    # Include initial wealth so a loss on the first day is a drawdown too.
    peak = equity.cummax().clip(lower=1.0)
    std = float(net.std(ddof=1)) if len(net) > 1 else 0
    benchmark = daily_returns.get("benchmark_net_return", pd.Series(0.0, index=daily_returns.index))
    excess = net - benchmark
    excess_std = float(excess.std(ddof=1)) if len(net) > 1 else 0
    return {
        "out_of_sample_sessions": len(net),
        "strategy_total_return_net": float(equity.iloc[-1] - 1),
        "strategy_annualized_return_net": float(equity.iloc[-1] ** (252 / len(net)) - 1) if equity.iloc[-1] > 0 else None,
        "strategy_max_drawdown_net": float((equity / peak - 1).min()),
        "strategy_sharpe_no_risk_free": float(net.mean() / std * math.sqrt(252)) if std > 0 else None,
        "benchmark_total_return_net": float((1 + benchmark).prod() - 1),
        "excess_total_return_net": float(equity.iloc[-1] / (1 + benchmark).prod() - 1),
        "information_ratio": float(excess.mean() / excess_std * math.sqrt(252)) if excess_std > 0 else None,
        "mean_daily_turnover": float(daily_returns["turnover"].mean()),
        "mean_daily_trading_cost": float(daily_returns["trading_cost"].mean()),
    }


def _simulate_account(
    panel: pd.DataFrame,
    predictions: pd.DataFrame,
    dates: pd.DatetimeIndex,
    top_fraction: float,
    top_k: int | None,
    rebalance_every: int,
    cost_bps: float,
    slippage_bps: float,
    initial_cash: float,
    max_weight: float,
    min_commission: float,
    baseline: bool,
    hold_buffer: int = 0,
    delisting_grace_sessions: int = 60,
    delisting_haircut: float = 0.0,
    trade_step: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    by_date = {
        pd.Timestamp(date): group.set_index("symbol").to_dict("index")
        for date, group in panel.groupby("date", sort=False)
    }
    signals = {pd.Timestamp(date): group.sort_values(["score", "symbol"], ascending=[False, True]) for date, group in predictions.groupby("date", sort=False)}
    all_dates = market_calendar(panel)
    date_index = {date: i for i, date in enumerate(all_dates)}
    holdings: dict[str, float] = {}
    marks: dict[str, float] = {}
    factors: dict[str, float] = {}
    last_quote_date: dict[str, pd.Timestamp] = {}
    cash = float(initial_cash)
    previous_nav = float(initial_cash)
    records, orders = [], []
    stale_count = 0
    corporate_actions = 0
    delisted_settlements = 0
    delisting_haircut_total = 0.0
    buffer_retained_total = 0
    partial_moves = 0
    unsettled_count = 0
    session_pos = {date: i for i, date in enumerate(all_dates)}
    for step, date in enumerate(dates):
        rows = by_date.get(date, {})
        # Adjust economic quantities from available total-return factors. These
        # synthetic shares are a research approximation, not broker share lots.
        for symbol in list(holdings):
            row = rows.get(symbol)
            if row and _positive(row.get("raw_open")) and _positive(row.get("open")):
                factor = float(row["open"]) / float(row["raw_open"])
                previous_factor = factors.get(symbol, factor)
                if previous_factor > 0 and abs(factor / previous_factor - 1) > 1e-7:
                    holdings[symbol] *= factor / previous_factor
                    corporate_actions += 1
                factors[symbol] = factor
        open_marks = {
            symbol: float(rows[symbol]["raw_open"]) if symbol in rows and _positive(rows[symbol].get("raw_open")) else marks[symbol]
            for symbol in holdings
        }
        market_pos = date_index[date]
        previous_date = all_dates[market_pos - 1] if market_pos > 0 else None
        # A holding that has produced no quote for a long stretch cannot be sold
        # through the normal path. Marking it at the last price forever silently
        # assumes full recovery, which is the stale-valuation defect. Settle it
        # to cash after a documented grace period so the outcome is explicit and
        # the benchmark cannot keep an untradable name on its books indefinitely.
        for symbol in list(holdings):
            if symbol in rows:
                last_quote_date[symbol] = date
            last_seen = last_quote_date.get(symbol, date)
            if session_pos[date] - session_pos.get(last_seen, session_pos[date]) < delisting_grace_sessions:
                continue
            quantity = holdings[symbol]
            recovery = marks.get(symbol) or open_marks.get(symbol) or 0.0
            proceeds = quantity * recovery * (1 - delisting_haircut)
            cash += proceeds
            delisting_haircut_total += quantity * recovery * delisting_haircut
            orders.append({"date": date, "signal_date": previous_date, "symbol": symbol, "side": "sell",
                           "status": "delisted_settlement", "reason": "no_quote_grace_expired",
                           "quantity": quantity, "price": recovery * (1 - delisting_haircut),
                           "commission": 0.0, "slippage": 0.0})
            del holdings[symbol]
            marks.pop(symbol, None)
            factors.pop(symbol, None)
            open_marks.pop(symbol, None)
            last_quote_date.pop(symbol, None)
            delisted_settlements += 1
        nav_open = cash + sum(holdings[s] * open_marks.get(s, marks.get(s, 0.0)) for s in holdings)
        day_signal = signals.get(previous_date)
        traded_amount = 0.0
        commission_total = 0.0
        slippage_total = 0.0
        blocked = 0
        if step % rebalance_every == 0 and day_signal is not None and not day_signal.empty:
            selection = day_signal if baseline else day_signal.loc[day_signal["score"] > 0]
            count = len(selection) if baseline else min(len(selection), top_k or max(1, math.ceil(len(selection) * top_fraction)))
            ranked = selection.head(count)
            if baseline or hold_buffer <= 0:
                selected = ranked
                buffer_retained = 0
            else:
                # Rank-buffer retention: an existing holding is kept while it
                # stays inside the wider window, instead of being sold the
                # moment it slips one rank. This is the turnover control the
                # Qlib TopkDropout workflow uses. Fresh entries still come only
                # from the top ``count`` names, so new money is not spread
                # thinner; the slot count stays fixed at ``count``.
                wider_symbols = list(selection.head(count + hold_buffer)["symbol"])
                keep = [symbol for symbol in wider_symbols if symbol in holdings]
                for symbol in ranked["symbol"]:
                    if len(keep) >= count:
                        break
                    if symbol not in keep:
                        keep.append(symbol)
                selected = selection.loc[selection["symbol"].isin(keep)].head(count)
                buffer_retained = sum(1 for symbol in selected["symbol"] if symbol not in set(ranked["symbol"]))
                buffer_retained_total += buffer_retained
            count = len(selected)
            weight = min(1 / count, 1.0 if baseline else max_weight) if count else 0.0
            desired: dict[str, float] = {}
            for symbol in selected["symbol"]:
                row = rows.get(symbol)
                # The decision uses yesterday's rank. Eligibility and order
                # limits are evaluated at the opening price, never later bars.
                if row and _positive(row.get("raw_open")):
                    lot = _lot_size(symbol)
                    target = math.floor(nav_open * weight / float(row["raw_open"]) / lot) * lot
                    current = holdings.get(symbol, 0.0)
                    if trade_step >= 1.0 or baseline:
                        desired[symbol] = target
                    else:
                        # Partial entries: build toward the target weight over
                        # several rebalances instead of jumping there. Because
                        # exits are immediate (see below) while entries only
                        # advance a fraction per period, a book whose target
                        # list turns over faster than the build schedule never
                        # reaches full investment. That is inherent to the rule:
                        # the idle cash is the price of trading less.
                        gap = target - current
                        move = math.floor(abs(gap) * trade_step / lot) * lot
                        desired[symbol] = current + (move if gap > 0 else -move)
                        partial_moves += 1
                else:
                    desired[symbol] = holdings.get(symbol, 0.0)
                    blocked += 1
                    orders.append({"date": date, "signal_date": previous_date, "symbol": symbol, "side": "buy" if symbol not in holdings else "rebalance", "status": "blocked", "reason": _block_reason(row, symbol, date, "buy") or "raw_price_missing", "quantity": 0.0, "price": None, "commission": 0.0, "slippage": 0.0})
            if trade_step < 1.0 and not baseline:
                # Exits are NOT stepped. Stepping them was tried and abandoned:
                # with a target list that turns over about 64% per period, slow
                # exits queue up dozens of stale names (average holdings blew up
                # from 10 to 55). A name that left the target list is sold at
                # this open as before; only entries and top-ups are smoothed.
                for symbol in list(holdings):
                    if symbol not in desired:
                        desired[symbol] = 0.0
            universe = sorted(set(holdings) | set(desired))
            # Sell first, retaining suspended or lower-limit holdings in NAV.
            for symbol in universe:
                old = holdings.get(symbol, 0.0)
                amount = max(0.0, old - desired.get(symbol, 0.0))
                if amount <= 1e-7:
                    continue
                row = rows.get(symbol)
                reason = _block_reason(row, symbol, date, "sell")
                if reason:
                    blocked += 1
                    orders.append({"date": date, "signal_date": previous_date, "symbol": symbol, "side": "sell", "status": "blocked", "reason": reason, "quantity": amount, "price": None, "commission": 0.0, "slippage": 0.0})
                    continue
                opening = float(row["raw_open"])
                price = opening * (1 - slippage_bps / 10_000)
                proceeds = amount * price
                fee = max(min_commission, proceeds * cost_bps / 10_000)
                # Extremely tiny synthetic residuals may be economically
                # unsellable. Keep them rather than creating negative cash.
                if proceeds <= fee:
                    continue
                cash += proceeds - fee
                holdings[symbol] = old - amount
                if holdings[symbol] <= 1e-7:
                    del holdings[symbol]
                traded_amount += amount * opening
                commission_total += fee
                slip = amount * (opening - price)
                slippage_total += slip
                orders.append({"date": date, "signal_date": previous_date, "symbol": symbol, "side": "sell", "status": "filled", "reason": "", "quantity": amount, "price": price, "commission": fee, "slippage": slip})
            for symbol in selected["symbol"]:
                old = holdings.get(symbol, 0.0)
                lot = _lot_size(symbol)
                amount = math.floor(max(0.0, desired.get(symbol, 0.0) - old) / lot) * lot
                if amount < lot:
                    continue
                row = rows.get(symbol)
                reason = _block_reason(row, symbol, date, "buy")
                if reason:
                    blocked += 1
                    orders.append({"date": date, "signal_date": previous_date, "symbol": symbol, "side": "buy", "status": "blocked", "reason": reason, "quantity": amount, "price": None, "commission": 0.0, "slippage": 0.0})
                    continue
                opening = float(row["raw_open"])
                price = opening * (1 + slippage_bps / 10_000)
                affordable = math.floor(max(0, cash - min_commission) / (price * (1 + cost_bps / 10_000)) / lot) * lot
                amount = min(amount, affordable)
                if amount < lot:
                    continue
                value = amount * price
                fee = max(min_commission, value * cost_bps / 10_000)
                cash -= value + fee
                holdings[symbol] = old + amount
                marks[symbol] = opening
                if _positive(row.get("open")) and _positive(row.get("raw_open")):
                    factors[symbol] = float(row["open"]) / float(row["raw_open"])
                traded_amount += amount * opening
                commission_total += fee
                slip = amount * (price - opening)
                slippage_total += slip
                orders.append({"date": date, "signal_date": previous_date, "symbol": symbol, "side": "buy", "status": "filled", "reason": "", "quantity": amount, "price": price, "commission": fee, "slippage": slip})
        stale_today = 0
        pending_settlement = 0
        unsettled_today = 0
        for symbol in holdings:
            row = rows.get(symbol)
            if row and _positive(row.get("raw_close")):
                marks[symbol] = float(row["raw_close"])
                continue
            # Every holding without a quote today is recorded, so a missing bar
            # never silently disappears from the series. The distinction that
            # matters for the research gate is whether the position is inside
            # the documented settlement window (normal suspension) or has
            # outlived it without being settled (an actual valuation defect).
            stale_today += 1
            age = session_pos[date] - session_pos.get(last_quote_date.get(symbol, date), session_pos[date])
            if age < delisting_grace_sessions:
                pending_settlement += 1
            else:
                unsettled_today += 1
        stale_count += stale_today
        unsettled_count += unsettled_today
        nav = cash + sum(quantity * marks.get(symbol, 0.0) for symbol, quantity in holdings.items())
        cost = (commission_total + slippage_total) / previous_nav
        net = nav / previous_nav - 1
        records.append({
            "date": date, "net_return": net, "gross_return": net + cost,
            "turnover": traded_amount / previous_nav, "trading_cost": cost,
            "holdings": len(holdings), "cash": cash, "equity": nav / initial_cash,
            "blocked_orders": blocked, "stale_positions": stale_today,
        })
        previous_nav = nav
    return pd.DataFrame(records), pd.DataFrame(orders, columns=["date", "signal_date", "symbol", "side", "status", "reason", "quantity", "price", "commission", "slippage"]), {
        "stale_valuation_count": stale_count,
        "unsettled_valuation_count": unsettled_count,
        "corporate_action_adjustments": corporate_actions,
        "delisted_settlements": delisted_settlements,
        "delisting_haircut": float(delisting_haircut),
        "delisting_haircut_total": float(delisting_haircut_total),
        "pending_settlement_positions": pending_settlement,
        "hold_buffer": int(hold_buffer),
        "trade_step": float(trade_step),
        "partial_moves": int(partial_moves),
        "buffer_retained_orders": int(buffer_retained_total),
        "ending_holdings": holdings,
    }


def simulate_portfolio(
    panel: pd.DataFrame,
    predictions: pd.DataFrame,
    top_fraction: float = 0.2,
    top_k: int | None = None,
    rebalance_every: int = 5,
    cost_bps: float = 10.0,
    slippage_bps: float = 5.0,
    initial_cash: float = 1_000_000,
    max_weight: float = 0.1,
    min_commission: float = 5.0,
    hold_buffer: int = 0,
    delisting_grace_sessions: int = 60,
    delisting_haircut: float = 0.0,
    trade_step: float = 1.0,
) -> PortfolioResult:
    if not 0 < top_fraction <= 1 or not 0 < max_weight <= 1:
        raise ValueError("股票比例及单股仓位上限必须在 (0,1]。")
    if rebalance_every < 1 or min(cost_bps, slippage_bps, min_commission) < 0 or slippage_bps >= 10_000 or initial_cash <= 0 or (top_k is not None and top_k < 1):
        raise ValueError("调仓间隔、成本和初始资金设置无效。")
    if hold_buffer < 0 or delisting_grace_sessions < 1 or not 0 <= delisting_haircut < 1 or not 0 < trade_step <= 1:
        raise ValueError("排名缓冲、退市结算宽限期或折价率设置无效。")
    if predictions.empty:
        raise ValueError("没有可回测的预测。")
    if "horizon" in predictions and predictions["horizon"].nunique() > 1:
        raise ValueError("每次组合回测只能使用一个预测周期。")
    data = panel.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["symbol"] = data["symbol"].astype(str).str.zfill(6)
    data = data.drop_duplicates(["date", "symbol"], keep="last")
    signals = predictions.copy()
    signals["date"] = pd.to_datetime(signals["date"])
    signals["symbol"] = signals["symbol"].astype(str).str.zfill(6)
    signals = signals.dropna(subset=["score"]).drop_duplicates(["date", "symbol"], keep="last")
    if signals.empty:
        raise ValueError("预测分数全部缺失，无法模拟组合。")
    data = data.loc[data["date"] >= signals["date"].min()].copy()
    # Keep quote dictionaries small for multi-year, multi-experiment research.
    quote_columns = ["date", "symbol", "open", "close", "raw_open", "raw_close", "raw_preclose", "tradestatus", "is_st"]
    data = data[[column for column in quote_columns if column in data]].copy()
    dates = market_calendar(data)
    dates = dates[dates > signals["date"].min()]
    # Stop at the first session following the final signal, rather than adding
    # arbitrary post-signal holding days if the price panel extends further.
    future_executions = dates[dates > signals["date"].max()]
    last_execution = future_executions.min() if len(future_executions) else pd.NaT
    if pd.notna(last_execution):
        dates = dates[dates <= last_execution]
    else:
        dates = dates[dates <= signals["date"].max()]
    if dates.empty:
        raise ValueError("信号之后没有行情，无法模拟成交。")
    kwargs = dict(panel=data, predictions=signals, dates=dates, top_fraction=top_fraction, top_k=top_k, rebalance_every=rebalance_every, cost_bps=cost_bps, slippage_bps=slippage_bps, initial_cash=initial_cash, max_weight=max_weight, min_commission=min_commission, hold_buffer=hold_buffer, delisting_grace_sessions=delisting_grace_sessions, delisting_haircut=delisting_haircut, trade_step=trade_step)
    strategy, trades, details = _simulate_account(**kwargs, baseline=False)
    benchmark, _, bench_details = _simulate_account(**kwargs, baseline=True)
    strategy["benchmark_net_return"] = benchmark["net_return"].to_numpy()
    strategy["benchmark_turnover"] = benchmark["turnover"].to_numpy()
    strategy["benchmark_trading_cost"] = benchmark["trading_cost"].to_numpy()
    strategy["universe_equal_weight_return"] = strategy["benchmark_net_return"]
    metrics = performance_metrics(strategy)
    metrics.update(details)
    metrics["benchmark_stale_valuation_count"] = bench_details["stale_valuation_count"]
    metrics["benchmark_unsettled_valuation_count"] = bench_details["unsettled_valuation_count"]
    metrics["benchmark_pending_settlement_positions"] = bench_details["pending_settlement_positions"]
    metrics["benchmark_delisted_settlements"] = bench_details["delisted_settlements"]
    metrics["pending_settlement_positions"] = details["pending_settlement_positions"]
    metrics["execution_data_complete"] = all(column in data and data[column].notna().all() for column in ("raw_open", "raw_close", "raw_preclose", "tradestatus", "is_st"))
    metrics["execution_assumptions"] = (
        f"次日开盘、保守涨跌停限制、现金与整手；固定综合费率和滑点；公司行动按复权因子近似再投资；"
        f"连续 {delisting_grace_sessions} 个交易日无行情视为退市，按最后价格扣减 {delisting_haircut:.0%} 后结算为现金；"
        f"排名缓冲 {hold_buffer} 位；退市实际回收现金、换股比例与特殊规则仍未完整建模。")
    return PortfolioResult(strategy, trades, metrics)
