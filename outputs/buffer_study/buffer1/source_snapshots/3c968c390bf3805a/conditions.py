"""As-of checks for a next-open paper entry, without creating any order.

These checks apply the same conservative daily-bar eligibility as the simulator.
They inspect the opening quote only: later high, low, volume and close must not
decide whether an opening entry was possible. A successful check is a paper
scenario, never a claim that the user holds cash or can trade at a past opening.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from .execution import _block_reason, _lot_size


SHANGHAI = timezone(timedelta(hours=8))
PAPER_SCOPE = "模拟开盘条件检查，未发送真实订单；不代表当前价格仍可成交"


def _number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _date(value: Any) -> pd.Timestamp | None:
    try:
        parsed = pd.Timestamp(value)
        if pd.isna(parsed):
            return None
        if parsed.tzinfo is not None:
            parsed = parsed.tz_convert(SHANGHAI).tz_localize(None)
        return parsed.normalize()
    except (TypeError, ValueError, OverflowError):
        return None


def _true(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "1.0", "yes"}


def evaluate_entry(
    signal: dict,
    quote: dict | None,
    as_of: datetime,
    policy: dict | None = None,
) -> dict:
    """Check one frozen signal against its execution-day opening quote.

    Naive ``as_of`` timestamps are interpreted in Shanghai, not host-local time.
    ``policy`` describes a simulated account; defaults are the project's research
    values. ``max_cash_available`` is optional and caps its hypothetical cash.
    This function never changes the supplied signal, quote or policy.
    """
    settings = {"top_k": 10, "initial_cash": 1_000_000.0, "max_weight": .1,
                "cost_bps": 10.0, "slippage_bps": 5.0, "min_commission": 5.0}
    settings.update(policy or {})
    timestamp = pd.Timestamp(as_of)
    if pd.isna(timestamp):
        raise ValueError("as_of 必须是有效的检查时间")
    timestamp = (timestamp.tz_localize(SHANGHAI) if timestamp.tzinfo is None
                 else timestamp.tz_convert(SHANGHAI))
    today = timestamp.tz_localize(None).normalize()
    details: dict[str, bool | None] = {}
    result = {"status": "数据不足", "reason": "", "checked_at": timestamp.isoformat(),
              "execution_checked": False, "condition_details": details,
              "paper_quantity": 0, "paper_execution_price": None,
              "paper_required_cash": None, "scope": PAPER_SCOPE}

    def finish(status: str, reason: str) -> dict:
        result.update(status=status, reason=reason)
        return result

    symbol = str(signal.get("symbol", "")).split(".")[-1].strip()
    if not symbol.isdigit() or len(symbol) > 6:
        return finish("数据不足", "股票代码缺失或不合法")
    symbol = symbol.zfill(6)
    entry_day = _date(signal.get("earliest_execution_date"))
    signal_day = _date(signal.get("signal_date", signal.get("date")))
    if signal_day is None or entry_day is None:
        return finish("数据不足", "信号日或已确认的最早执行交易日缺失")
    details["signal_precedes_execution"] = signal_day < entry_day
    if not details["signal_precedes_execution"]:
        return finish("数据不足", "信号日必须早于执行日，无法使用当日完整收盘数据买入同日开盘")
    opening = entry_day.tz_localize(SHANGHAI) + pd.Timedelta(hours=9, minutes=30)
    closing = entry_day.tz_localize(SHANGHAI) + pd.Timedelta(hours=15)
    details["within_execution_window"] = opening <= timestamp < closing
    details["signal_current"] = not _true(signal.get("is_stale", False)) and signal.get("status") != "失效"
    if not details["signal_current"] or today > entry_day or timestamp >= closing:
        return finish("失效", "信号已过本次执行窗口或已标记过期，需要新行情重新计算；不能追认过去开盘成交")
    if today < signal_day:
        return finish("数据不足", "检查时间早于信号日期，不能使用未来信号")
    if timestamp < signal_day.tz_localize(SHANGHAI) + pd.Timedelta(hours=16):
        return finish("数据不足", "信号日完整日线尚未确认收盘，不能提前使用收盘信号")

    gate = signal.get("research_gate")
    gate = gate.get("status") if isinstance(gate, dict) else gate
    details["research_passed"] = str(gate).lower() in {"passed", "pass", "通过", "已通过"}
    if not details["research_passed"]:
        return finish("等待", "研究筛选尚未通过或缺少有效筛选结果，仅保留研究观察")
    rank = _number(signal.get("rank"))
    score = _number(signal.get("score"))
    top_k = _number(settings.get("top_k"))
    if rank is None or score is None or top_k is None or top_k < 1 or top_k != int(top_k):
        return finish("数据不足", "排名、模型分数或候选数量配置无效")
    details["rank_eligible"] = rank >= 1 and rank == int(rank) and rank <= top_k
    details["score_positive"] = score > 0
    if not details["rank_eligible"] or not details["score_positive"]:
        return finish("等待", "排名或相对分数未达到预设候选条件，相对分数不代表绝对盈利")
    if signal.get("status") == "数据不足":
        return finish("数据不足", "信号生成时的数据校验未通过，需要修复后重新预测")
    if timestamp < opening:
        return finish("研究候选", "开盘执行时点尚未到达，开盘报价、交易状态和模拟现金条件待确认")
    if quote is None:
        return finish("数据不足", "执行日开盘报价尚不可用，不能确认模拟条件")
    quote_day = _date(quote.get("date"))
    details["quote_date_matches"] = quote_day == entry_day
    if quote_day is None or quote_day != entry_day:
        return finish("数据不足", "报价日期与本次执行日不一致，禁止用其他日期报价替代")
    if "symbol" in quote:
        quote_symbol = str(quote["symbol"]).split(".")[-1].strip().zfill(6)
        if quote_symbol != symbol:
            return finish("数据不足", "报价证券与信号证券不一致")
    available_at = quote.get("available_at")
    if available_at is not None:
        try:
            available = pd.Timestamp(available_at)
            available = available.tz_localize(SHANGHAI) if available.tzinfo is None else available.tz_convert(SHANGHAI)
            if pd.isna(available) or available > timestamp:
                return finish("数据不足", "报价在检查时点尚未可用，不能提前读取未来报价")
        except (TypeError, ValueError):
            return finish("数据不足", "报价可用时间无效")
    prepared = {key: _number(quote.get(key)) for key in ("raw_open", "raw_preclose", "tradestatus", "is_st")}
    details["opening_price_valid"] = prepared["raw_open"] is not None and prepared["raw_open"] > 0
    details["preclose_valid"] = prepared["raw_preclose"] is not None and prepared["raw_preclose"] > 0
    details["trading_status_known"] = prepared["tradestatus"] in (0, 1)
    details["risk_status_known"] = prepared["is_st"] in (0, 1)
    if not all(details[key] for key in ("opening_price_valid", "preclose_valid", "trading_status_known", "risk_status_known")):
        return finish("数据不足", "实际开盘价、昨收价、交易状态或风险警示信息缺失/无效")
    result["execution_checked"] = True
    reason = _block_reason(prepared, symbol, entry_day, "buy")
    details["tradable_at_open"] = reason is None
    if reason is not None:
        reasons = {"suspended": "执行日停牌", "risk_warning": "风险警示证券不进入当前新买入候选",
                   "limit_up": "开盘报价触及保守涨停买入限制，日线无法确认排队成交"}
        return finish("等待", reasons.get(reason, "未满足模拟成交条件：" + reason))

    initial_cash = _number(settings.get("initial_cash"))
    portfolio_value = _number(settings.get("portfolio_value", initial_cash))
    cash = _number(settings.get("max_cash_available", initial_cash))
    max_weight = _number(settings.get("max_weight"))
    cost_bps = _number(settings.get("cost_bps"))
    slippage_bps = _number(settings.get("slippage_bps"))
    min_commission = _number(settings.get("min_commission"))
    if (initial_cash is None or initial_cash <= 0 or portfolio_value is None or portfolio_value <= 0
            or cash is None or cash < 0 or max_weight is None or not 0 < max_weight <= 1
            or cost_bps is None or cost_bps < 0 or slippage_bps is None or not 0 <= slippage_bps < 10000
            or min_commission is None or min_commission < 0):
        return finish("数据不足", "模拟账户的资金、仓位或费用配置不合法；不能据此判断用户真实账户")
    paper_price = prepared["raw_open"] * (1 + slippage_bps / 10000)
    lot = _lot_size(symbol)
    budget = min(cash, portfolio_value * max_weight)
    # Both notional + minimum fee and notional * (1 + rate) must fit. This
    # handles minimum commissions without charging both fee branches at once.
    affordable_shares = min(max(0, budget - min_commission) / paper_price,
                            max(0, budget) / (paper_price * (1 + cost_bps / 10000)))
    quantity = max(0, math.floor((affordable_shares + 1e-9) / lot) * lot)
    value = quantity * paper_price
    fee = max(min_commission, value * cost_bps / 10000) if quantity else 0.0
    required_cash = value + fee
    details["cash_for_board_lot"] = quantity >= lot and required_cash <= budget + 1e-8
    result.update(paper_quantity=quantity, paper_execution_price=paper_price,
                  paper_required_cash=required_cash, paper_budget=budget, paper_lot_size=lot,
                  paper_commission=fee)
    if not details["cash_for_board_lot"]:
        return finish("等待", "模拟可用现金或单股目标仓位不足以支付一手及费用")
    return finish("条件满足", "预设研究门槛与开盘模拟条件已满足；未发送真实订单，也不代表当前仍能按过去开盘价成交")
