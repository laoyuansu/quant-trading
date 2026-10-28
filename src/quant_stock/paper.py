"""模拟盘执行台账：逐笔记录委托、基准价与成交，用于估计执行成本。

这里的"滑点"只能指一件事——**模拟成交价相对某个可观测基准价的偏离**。真实
滑点需要一个会回话的对手方（真实券商回报），而本项目明确不连接券商，因此
本模块不做真实下单，也不宣称测得真实滑点。

能做且有价值的是两件事：

1. 把每笔委托的**基准价**（信号日次日的开盘价）冻结记录下来，不允许事后修改；
2. 用后续行情回填**基准价 vs 当日 VWAP** 的偏离，这是日线数据能给出的、
   真实存在的执行成本下界——它衡量"按开盘一次性打出去"相对"按全天均价
   慢慢做"的差别。

模拟盘自己的成交价由模拟器给出，不构成对真实滑点的证据，因此不参与估计，
只作为条件核对留档。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .data import PROJECT_ROOT
from .research import now, research_panel, write_json

LEDGER = PROJECT_ROOT / "outputs" / "paper" / "execution"
ORDERS = LEDGER / "orders.csv"
FILLS = LEDGER / "fills.csv"
POSITIONS = LEDGER / "positions.csv"
REPORT = LEDGER / "slippage_report.json"


SETTLED_STATUS = "已回填"


def _append_unique(path: Path, rows: pd.DataFrame, key: list[str],
                   replace_where: tuple[str, object] | None = None,
                   upgrade_pending: bool = False) -> pd.DataFrame:
    """Append rows that are not already present, keeping the file immutable otherwise.

    Two controlled exceptions exist, because the ledger has two kinds of rows:
    a *commitment* (an order, a position event) is written once and never
    revised, while a *measurement* (a fill) is recorded when its session's quote
    is still missing and is only completed later.

    ``replace_where`` drops stored rows sharing one column value. Recording
    orders needs this: direction depends on the position book at the moment of
    recording, so re-running the same signal date after a settlement must not be
    silently ignored in favour of the earlier, now-stale guess.

    ``upgrade_pending`` lets an unfinished measurement be replaced by a finished
    one. Without it ``drop_duplicates(keep="first")`` keeps the *stored* row, so
    a row written as "等待入场日行情" could never later become "已回填" — every
    order would stay forever pending no matter how many times ``paper-settle``
    ran, and the cost estimate would have no observations at all. A row that is
    already settled is still never overwritten, so a measurement taken under one
    day's data cannot be silently rewritten by a later revision.
    """
    if path.exists():
        existing = pd.read_csv(path, dtype={"symbol": str})
        if replace_where is not None:
            column, value = replace_where
            if column in existing:
                existing = existing.loc[existing[column] != value]
        if upgrade_pending and "status" in existing and key:
            incoming = set(rows[key[0]].astype(str))
            pending = existing[key[0]].astype(str).isin(incoming) & existing["status"].ne(SETTLED_STATUS)
            existing = existing.loc[~pending]
        for column in existing.columns:
            if column not in rows:
                rows[column] = np.nan
        rows = rows[[c for c in existing.columns if c in rows]]
        merged = pd.concat([existing, rows], ignore_index=True)
        merged = merged.drop_duplicates(subset=key, keep="first")
    else:
        merged = rows
    frame = merged.copy()
    _write_atomically(path, frame)
    return frame


def _write_atomically(path: Path, frame: pd.DataFrame) -> None:
    """Replace the ledger only once the new contents are fully on disk.

    ``frame.to_csv(path)`` truncates the file before writing, so a crash, a
    full disk or a killed process between those two moments leaves a truncated
    ledger — and the ledger is append-only evidence that cannot be rebuilt: it
    is the only record of what the strategy committed to on a given signal
    date. Writing to a sibling temp file and renaming over the original makes
    the replacement atomic on every platform this runs on, so the file is
    always either the old complete ledger or the new complete one.

    ``os.replace`` rather than ``Path.replace`` for the same reason the rename
    matters: it is atomic on Windows too, where a plain copy-over is not.
    """
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    os.replace(temp, path)


def current_positions(positions_path: Path | None = None) -> dict[str, dict]:
    """Replay the position event log into the set of names currently held.

    The log is an append-only set of OPEN/CLOSE events, one per executed order.
    Fills are deliberately *not* used as the position source: ``fills.csv``
    contains sell rows too, so treating "has a fill" as "is held" would leave a
    sold name marked as held forever. That defect was present before this log
    existed and is what this function replaces.

    A name is held when its most recent event is OPEN. Events are ordered by
    entry date and then by order id, so the result does not depend on file order.
    """
    path = Path(positions_path) if positions_path is not None else POSITIONS
    if not path.exists():
        return {}
    log = pd.read_csv(path, dtype={"symbol": str})
    if log.empty:
        return {}
    log["symbol"] = log["symbol"].astype(str).str.zfill(6)
    log["entry_date"] = pd.to_datetime(log["entry_date"], errors="coerce")
    log = log.sort_values(["entry_date", "order_id"], kind="stable")
    held: dict[str, dict] = {}
    for event in log.itertuples():
        symbol = str(event.symbol)
        if str(event.event).upper() == "OPEN":
            held[symbol] = {"entry_date": event.entry_date, "order_id": event.order_id}
        else:
            held.pop(symbol, None)
    return held


def _sessions_between(earlier, later) -> int | None:
    """Signed count of trading sessions from `earlier` to `later`.

    Positive when `later` is ahead: the sessions strictly after `earlier` and up
    to and including `later`. Negative in the other order, so a caller can tell
    "not yet due" from "already behind the booked date" instead of both collapsing
    to zero.
    """
    from .research import calendar_dates
    calendar = calendar_dates()
    if len(calendar) == 0:
        return None
    earlier, later = pd.Timestamp(earlier).normalize(), pd.Timestamp(later).normalize()
    if later >= earlier:
        return int(((calendar > earlier) & (calendar <= later)).sum())
    return -int(((calendar > later) & (calendar <= earlier)).sum())


def last_signal_date(orders_path: Path | None = None):
    """The most recent signal date already recorded, or None for an empty ledger."""
    path = Path(orders_path) if orders_path is not None else ORDERS
    if not path.exists():
        return None
    orders = pd.read_csv(path, dtype={"symbol": str})
    if orders.empty or "signal_date" not in orders:
        return None
    return pd.to_datetime(orders["signal_date"], errors="coerce").max()


def rebalance_due(signal_date, horizon: int, previous_signal=None) -> bool:
    """Whether `horizon` trading sessions have passed since the last rebalance.

    The backtest steps its counter from the first evaluated session, so its phase
    is an artifact of where the prediction history happens to start. The ledger
    is a forward measurement and cannot inherit that phase, so it defines its own
    schedule: the first entry seeds it, and every later entry lands exactly
    `horizon` sessions after the previous one.

    Enforcing this matters more than it looks. Recording on an off-schedule date
    halves the effective rebalance interval, which doubles turnover and would
    make the measured execution cost describe a strategy nobody backtested.

    Re-recording the same signal date is allowed — that is the settlement rerun,
    which has to refresh the direction from the position book. An empty ledger
    accepts its first entry; an unreadable calendar passes rather than freezing
    the ledger.
    """
    if previous_signal is None:
        return True
    elapsed = _sessions_between(previous_signal, signal_date)
    if elapsed is None:
        return True
    if elapsed < 0:
        return False          # older than what is already booked: never a new rebalance
    return elapsed % horizon == 0


def _selected_horizon() -> int:
    """The horizon whose strategy the ledger shadows, chosen by net excess.

    Read from the research summary rather than from ``config.toml`` on purpose:
    ``config.toml`` is hashed into every experiment cache key, so adding a key
    there would invalidate all 12 cached runs and burn the remaining budget on a
    re-train that proves nothing.

    ``summary["metrics"]`` is NOT used: ``run_research`` hardcodes
    ``main = selected.get("5", ...)``, so that field always names the 5-day
    experiment regardless of which horizon performed best. Following it made the
    ledger record 5-day names while every downstream reading assumes 10-day.
    Instead the best horizon is taken from ``selected_by_horizon`` by the same
    net excess the research plan ranks on.
    """
    path = PROJECT_ROOT / "outputs" / "research" / "summary.json"
    if path.exists():
        summary = json.loads(path.read_text(encoding="utf-8"))
        by_horizon = summary.get("selected_by_horizon") or {}
        scored = []
        for key, choice in by_horizon.items():
            try:
                value = float(choice.get("excess_total_return", float("-inf")))
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                scored.append((value, int(key)))
        if scored:
            return max(scored)[1]
    return 10


def record_orders(config: dict, horizon: int | None = None) -> pd.DataFrame:
    """Freeze the planned order list for the next session, with its reference price.

    The reference price is the session's own opening price, which is the price the
    research backtest assumes. Recording it at signal time (before the session
    opens) is what makes a later comparison meaningful: the number cannot be
    chosen after seeing the outcome.

    The horizon matters: ``latest_candidates`` stacks the 5/10/20-day models one
    after another, so a bare ``head(top_k)`` records the 5-day list while every
    later step assumes the 10-day one. The list is filtered to one horizon, and
    the rebalance cadence is that horizon.
    """
    candidates_path = PROJECT_ROOT / "outputs" / "research" / "latest_candidates.csv"
    if not candidates_path.exists():
        raise FileNotFoundError("请先运行 predict 生成候选，再记录模拟盘委托。")
    candidates = pd.read_csv(candidates_path, dtype={"symbol": str})
    if candidates.empty:
        raise ValueError("候选为空，没有可记录的委托。")

    research = config.get("research", {})
    horizon = int(horizon) if horizon is not None else _selected_horizon()
    if "horizon" in candidates:
        candidates = candidates.loc[pd.to_numeric(candidates["horizon"], errors="coerce") == horizon]
        if candidates.empty:
            raise ValueError(f"候选文件中没有 {horizon} 日模型的结果，无法记录与该周期一致的委托。")
    top_k = int(research.get("top_k", 10))
    actionable = candidates.loc[candidates.get("status", "") == "条件满足"].head(top_k)
    if actionable.empty:
        # Fall back to the ranked head so the experiment still records what the
        # strategy WOULD have traded; status is kept so the analysis can filter.
        actionable = candidates.head(top_k)
    actionable = actionable.copy()
    actionable["symbol"] = actionable["symbol"].astype(str).str.zfill(6)
    signal_date = pd.Timestamp(actionable["signal_date"].iloc[0])
    previous = last_signal_date()
    if not rebalance_due(signal_date, horizon, previous_signal=previous):
        print(f"{signal_date.date()} 距上次调仓 {previous.date() if previous is not None else '-'} "
              f"尚未满 {horizon} 个交易日，本轮不记录新委托；持仓与既有委托保持不变。")
        return pd.read_csv(ORDERS, dtype={"symbol": str}) if ORDERS.exists() else pd.DataFrame()
    # Direction comes from the position log. A name currently held and still in
    # the target list is a top-up; a name not held is an entry; a name held but
    # no longer in the target list is an exit, and those exits have to be
    # recorded explicitly because they are the other half of every rebalance.
    held = current_positions()
    target = set(actionable["symbol"])
    in_target = actionable["symbol"].isin(held)
    # Both cases buy: an entry and a top-up differ in size, not in direction.
    actionable["side"] = "buy"
    actionable["action"] = np.where(in_target, "add", "open")

    exits = pd.DataFrame([
        {"symbol": symbol, "action": "close", "side": "sell",
         "side_basis": "持仓台账中有该股，但本期目标名单已无此股",
         "score": np.nan, "rank": np.nan, "status": "退出",
         "research_gate": actionable["research_gate"].iloc[0] if "research_gate" in actionable else np.nan,
         "signal_date": actionable["signal_date"].iloc[0],
         "earliest_execution_date": actionable["earliest_execution_date"].iloc[0]}
        for symbol in sorted(set(held) - target)
    ])
    actionable["side_basis"] = np.where(in_target, "持仓台账中已有该股，本期仍在目标名单", "持仓台账中无该股，本期进入目标名单")
    combined = pd.concat([actionable, exits], ignore_index=True) if not exits.empty else actionable
    combined["order_id"] = [
        hashlib.sha256(f"{row.signal_date}|{row.symbol}|{row.side}".encode()).hexdigest()[:16]
        for row in combined.itertuples()
    ]
    combined["recorded_at"] = now()
    combined["holding_before"] = combined["symbol"].isin(held)
    # Which model produced this list. Orders booked before this column existed
    # carry no value; that is recorded as unknown rather than back-filled from
    # the current config, which may no longer be the horizon that was used.
    combined["horizon"] = horizon
    actionable = combined
    actionable["reference_price"] = np.nan   # filled once the session's open is known
    actionable["reference_source"] = "待回填：信号次日未复权开盘价"
    columns = ["order_id", "recorded_at", "signal_date", "earliest_execution_date", "symbol",
               "action", "side", "side_basis", "holding_before", "horizon",
               "score", "rank", "status", "research_gate", "reference_price", "reference_source"]
    for column in columns:
        if column not in actionable:
            actionable[column] = np.nan
    rows = actionable[columns]
    LEDGER.mkdir(parents=True, exist_ok=True)
    # Re-running the same signal date replaces that date's plan: the direction is
    # only knowable from the position book, which may have moved since.
    return _append_unique(ORDERS, rows, ["order_id"],
                          replace_where=("signal_date", rows["signal_date"].iloc[0]))


def settle_orders(config: dict) -> pd.DataFrame:
    """Fill reference prices from realised quotes and measure deviation from VWAP.

    Nothing here is a simulated fill. The measured quantity is how far the price
    the backtest assumes (the session open) sits from the session's
    volume-weighted average price, which is the closest thing daily bars can
    offer to an execution-cost estimate.
    """
    if not ORDERS.exists():
        raise FileNotFoundError("尚无模拟盘委托，请先运行 paper-orders。")
    orders = pd.read_csv(ORDERS, dtype={"symbol": str})
    orders["symbol"] = orders["symbol"].astype(str).str.zfill(6)

    panel, _ = research_panel(config)
    panel = panel.dropna(subset=["raw_open", "amount", "volume"]).copy()
    panel["vwap"] = panel["amount"] / panel["volume"].replace(0, np.nan)
    lookup = panel.set_index(["symbol", "date"])

    rows = []
    for order in orders.itertuples():
        entry = pd.to_datetime(order.earliest_execution_date, errors="coerce")
        record = {"order_id": order.order_id, "symbol": order.symbol, "side": order.side,
                  "action": getattr(order, "action", "open" if order.side == "buy" else "close"),
                  # Stored as a plain date string, matching orders.csv. Keeping
                  # it as a Timestamp leaves the column datetime64, and to_csv
                  # then writes "2026-10-28 00:00:00" beside a bare "2026-10-28"
                  # — two formats for the same day in one joined table.
                  "entry_date": entry.strftime("%Y-%m-%d") if pd.notna(entry) else "",
                  "reference_price": np.nan, "vwap": np.nan,
                  "open_vs_vwap_bps": np.nan, "settled_at": now(),
                  "status": "等待入场日行情"}
        if pd.isna(entry):
            record["status"] = "缺少执行日期"
            rows.append(record)
            continue
        key = (order.symbol, entry)
        if key not in lookup.index:
            rows.append(record)
            continue
        quote = lookup.loc[key]
        opening = float(quote["raw_open"])
        vwap = float(quote["vwap"]) if pd.notna(quote["vwap"]) else np.nan
        record["reference_price"] = opening
        record["vwap"] = vwap
        if opening > 0 and np.isfinite(vwap) and vwap > 0:
            deviation = (opening / vwap - 1) * 10_000
            # A buy executed at the open pays this deviation; a sell receives it.
            record["open_vs_vwap_bps"] = deviation if order.side == "buy" else -deviation
            record["status"] = SETTLED_STATUS
        else:
            record["status"] = "行情可用但缺少成交额，无法计算VWAP"
        rows.append(record)
    frame = pd.DataFrame(rows)
    LEDGER.mkdir(parents=True, exist_ok=True)
    # A fill row starts as "等待入场日行情" and is completed by a later settle run.
    # It must be allowed to upgrade, unlike an order or a position event.
    settled = _append_unique(FILLS, frame, ["order_id"], upgrade_pending=True)
    _sync_positions()
    return settled


def _sync_positions() -> pd.DataFrame:
    """Mirror every settled fill into the position event log, once.

    Only rows that actually produced a reference price become events: an order
    still waiting for its session must not change what the book holds.
    """
    if not FILLS.exists():
        return pd.DataFrame()
    fills = pd.read_csv(FILLS, dtype={"symbol": str})
    settled = fills.loc[fills["status"] == SETTLED_STATUS].copy()
    if settled.empty:
        return pd.DataFrame()
    settled["symbol"] = settled["symbol"].astype(str).str.zfill(6)
    settled["event"] = np.where(
        settled.get("action", pd.Series("", index=settled.index)).eq("close") | settled["side"].eq("sell"),
        "CLOSE", "OPEN")
    events = settled[["order_id", "entry_date", "symbol", "event", "side"]].copy()
    events["recorded_at"] = now()
    LEDGER.mkdir(parents=True, exist_ok=True)
    return _append_unique(POSITIONS, events, ["order_id"])


def summarise(fills_path: Path = FILLS, report_path: Path | None = None) -> dict:
    """Describe the observed execution cost, with its coverage stated honestly.

    ``report_path`` defaults to the production location only when the production
    fills file is the one being read, so a caller analysing a scratch file cannot
    overwrite the real report.
    """
    if not fills_path.exists():
        raise FileNotFoundError("尚无回填记录，请先运行 paper-settle。")
    fills = pd.read_csv(fills_path, dtype={"symbol": str})
    usable = fills.loc[fills["status"] == SETTLED_STATUS].dropna(subset=["open_vs_vwap_bps"])
    if usable.empty:
        return {"status": "数据不足", "note": "没有任何已回填的执行记录。", "n": 0}
    values = usable["open_vs_vwap_bps"].astype(float)
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else float("nan")
    half_width = 1.96 * sd / np.sqrt(n) if n > 1 and sd > 0 else float("nan")
    report = {
        "status": "已测量下界" if n >= 30 else "样本不足，仅记描述统计",
        "n": n,
        "mean_bps": mean,
        "median_bps": float(values.median()),
        "sd_bps": sd,
        "p05_bps": float(values.quantile(.05)),
        "p95_bps": float(values.quantile(.95)),
        "ci95_half_width_bps": half_width,
        "interpretation": (
            "这是按信号次日开盘一次性成交，相对该日成交量加权均价的偏离。"
            "它不是真实滑点：真实滑点还包含买卖价差、排队和冲击，"
            "这些需要券商回报，日线数据无法给出。"
        ),
        "generated_at": now(),
    }
    if report_path is None and Path(fills_path).resolve() == FILLS.resolve():
        report_path = REPORT
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        write_json(Path(report_path), report)
    return report
