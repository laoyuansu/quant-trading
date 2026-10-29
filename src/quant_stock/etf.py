"""Exchange-traded funds as standalone instruments, never cross-section members.

Why this is a separate track
----------------------------
The research universe is a cross-section of *stocks*, and its whole model is
built on that: labels are demeaned across the members trading on a given date
(so a score means "better than its peers"), the portfolio picks a top-k subset,
and the benchmark is that same universe held equally. An ETF dropped into that
panel is not a smaller universe or a larger one — it is a different strategy,
because the fund would be scored against and benchmarked against a set of
individual stocks it has no cross-sectional relationship with. The inventory
generator already encodes this judgement: ``classify_security`` accepts only
provider type ``"1"`` (stocks), and 513770 sits in ``excluded.csv`` with the
reason "not a declared stock in supported A-share code families".

So an ETF is tracked here as one instrument with its own price series, its own
quality checks and its own report. Nothing in this module writes under
``data/raw`` or ``outputs/research``, and nothing here participates in the
experiment ledger.

Two provider defects this module exists to repair
-------------------------------------------------
1. **Adjustment is a no-op for funds.** BaoStock's ``adjustflag`` 2 (forward)
   and 3 (none) return byte-identical prices for 513770. That is not a bug for
   a stock — a fund has no dividend-adjusted price series to speak of — but it
   means the split that a fund *does* have is left in the series as a cliff.
   513770 halved its share price on 2025-09-01 (preclose 0.589 against a prior
   close of 1.178); uncorrected, a backtest records a fabricated -49% day.
   ``correct_corporate_actions`` rebuilds continuity from ``preclose``, which
   is the one field the provider *does* restate across the event.

2. **``isST`` is filled with 1 for every fund.** All five ETFs probed
   (513770, 513330, 159792, 510300, 588000) report ``isST=1`` for exactly the
   same 195 sessions from 2026-01-05 onward. A fund cannot carry a risk-warning
   designation, so this is a provider field defect, not a signal. Left alone it
   would make ``execution._block_reason`` refuse every purchase forever. The
   raw value is kept in ``is_st_raw`` so the override is auditable rather than
   invisible.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

from .data import (
    PROJECT_ROOT, _archive_if_changed, _close_baostock_session,
    _configure_socket_timeout, _utc_now, normalize_symbol, result_frame,
    _write_json,
)

SHANGHAI = timezone(timedelta(hours=8))
ETF_ROOT = PROJECT_ROOT / "data" / "etf"
ETF_RAW_DIR = ETF_ROOT / "raw"
OUTPUT = PROJECT_ROOT / "outputs" / "etf"

#: Codes the provider's ``query_stock_basic`` reports as type 5 (funds), mapped
#: to their listed names. Kept here rather than read back from the provider so a
#: report can name an instrument without a network round trip.
KNOWN_FUNDS = {
    "513770": "华宝中证港股通互联网ETF",
    "513330": "华夏恒生互联网科技业ETF(QDII)",
    "159792": "富国中证港股通互联网ETF",
    "513050": "易方达中证海外中国互联网50(QDII-ETF)",
    "510300": "华泰柏瑞沪深300ETF",
    "588000": "华夏上证科创板50ETF",
}

_PRICE_COLUMNS = ("open", "high", "low", "close", "preclose")
_ETF_FIELDS = "date,open,high,low,close,preclose,volume,amount,tradestatus,isST,pctChg,turn"

#: A mismatch between ``preclose`` and the previous close larger than this is
#: treated as a change in the number of shares (split or consolidation) rather
#: than rounding. Share ratios are drawn from a discrete set of round values; a
#: cash distribution is smaller and arbitrary. The threshold is a heuristic, so
#: every mismatch is recorded in the report whether or not it was corrected —
#: the reader can see what was classified as what.
SPLIT_THRESHOLD = 0.01


class ETFError(RuntimeError):
    """Raised when an ETF series cannot be made trustworthy."""


def is_fund(symbol: str) -> bool:
    """Whether a code sits in the fund families rather than the stock families.

    Only used to refuse an obvious mismatch early. The authoritative signal is
    the provider's ``type`` field in ``query_stock_basic``, which
    ``describe_fund`` reads when a network round trip is acceptable.
    """
    code = normalize_symbol(symbol)
    return code.startswith(("15", "16", "50", "51", "56", "58"))


def _provider_code(symbol: str) -> str:
    """Exchange prefix for a fund code.

    The stock rule in ``data._baostock_code`` maps a leading 5 to Shanghai,
    which is right for 51x/56x/58x and wrong for the Shenzhen-listed 15x/16x
    funds. ETFs are the one place the two families share no prefix, so this is
    a separate rule rather than a widening of the stock one.
    """
    code = normalize_symbol(symbol)
    if code.startswith(("15", "16")):
        return f"sz.{code}"
    if code.startswith(("50", "51", "56", "58")):
        return f"sh.{code}"
    raise ETFError(f"无法推断基金 {code} 的交易所：既非深市 15/16 开头，也非沪市 50/51/56/58 开头。")


def _describe_fund_logged(symbol: str) -> dict:
    """Fund metadata within an already-open session."""
    code = _provider_code(symbol)
    frame = result_frame(bs.query_stock_basic(code=code))
    if frame.empty:
        raise ETFError(f"数据源没有 {code} 的基本信息。")
    row = frame.iloc[0].to_dict()
    return {"code": row.get("code"), "name": row.get("code_name"),
            "ipo_date": row.get("ipoDate"), "out_date": row.get("outDate"),
            "provider_type": str(row.get("type", "")),
            "is_fund": str(row.get("type", "")) == "5"}


def describe_fund(symbol: str) -> dict:
    """Provider metadata for one fund, in a session of its own."""
    login = bs.login()
    if login.error_code != "0":
        raise ConnectionError(f"BaoStock login failed: {login.error_code} {login.error_msg}")
    _configure_socket_timeout()
    try:
        return _describe_fund_logged(symbol)
    finally:
        _close_baostock_session()


def correct_corporate_actions(frame: pd.DataFrame, threshold: float = SPLIT_THRESHOLD
                              ) -> tuple[pd.DataFrame, list[dict]]:
    """Rebuild a continuous price series across share-count changes.

    The provider restates ``preclose`` across a split even when its adjustment
    flags do nothing, so the ratio ``preclose / prior close`` is the exact
    factor by which the share count changed. Rows strictly before the event are
    back-adjusted by that factor, which is the only transformation that makes
    ``preclose`` equal the previous corrected close for every row.

    Volume is scaled by the inverse so turnover value is preserved: halving the
    price while leaving volume untouched would halve the apparent amount traded.

    Returns the corrected frame and one record per mismatch, corrected or not.
    """
    if frame.empty:
        return frame.copy(), []
    data = frame.copy().sort_values("date").reset_index(drop=True)
    for column in (*_PRICE_COLUMNS, "volume"):
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    # Some funds arrive with volume as an integer column. A share-count change
    # scales volume by a non-integer factor, so the column must be float before
    # any adjustment; otherwise pandas raises on the assignment. 510300 failed
    # this way while 513770 happened to arrive already float.
    if "volume" in data and pd.api.types.is_integer_dtype(data["volume"]):
        data["volume"] = data["volume"].astype(float)
    prior = data["close"].shift(1)
    ratio = data["preclose"] / prior
    # The first row has no prior close, and a suspension resumption can leave a
    # gap the ratio cannot express. Both are NaN here and are skipped.
    mismatch = ratio.notna() & ((ratio - 1).abs() > 1e-9)
    events: list[dict] = []
    cumulative = 1.0
    # Walk backwards so each event's factor is applied to everything before it
    # and nothing after it; walking forwards would need the full event list up
    # front and one pass per event.
    for index in data.index[mismatch][::-1]:
        factor = float(ratio.iloc[index])
        deviation = factor - 1.0
        corrected = abs(deviation) > threshold
        events.append({
            "date": str(pd.Timestamp(data.loc[index, "date"]).date()),
            "prior_close": float(prior.iloc[index]),
            "preclose": float(data.loc[index, "preclose"]),
            "ratio": factor,
            "kind": "share_count_change" if corrected else "small_mismatch_not_corrected",
            "corrected": corrected,
        })
        if not corrected:
            continue
        earlier = data.index < index
        for column in _PRICE_COLUMNS:
            if column in data:
                data.loc[earlier, column] = data.loc[earlier, column] * factor
        if "volume" in data:
            data.loc[earlier, "volume"] = data.loc[earlier, "volume"] / factor
        cumulative *= factor
    events.reverse()
    data.attrs["cumulative_adjustment"] = cumulative
    return data, events


def sanitize_risk_warning(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Force ``is_st`` to zero for a fund and say how much was overridden.

    A fund cannot be placed under risk warning, so a non-zero ``isST`` from the
    provider is a field defect. It is not merely cosmetic: ``execution`` treats
    a non-zero ``is_st`` as a hard block on purchases, so leaving it would make
    the instrument permanently unbuyable from the date the provider started
    filling the field.
    """
    data = frame.copy()
    raw = (pd.to_numeric(data["is_st"], errors="coerce") if "is_st" in data
           else pd.Series(np.nan, index=data.index))
    non_zero = raw.fillna(0) != 0
    first = None
    if non_zero.any() and "date" in data:
        first = str(pd.Timestamp(data.loc[non_zero, "date"].min()).date())
    data["is_st_raw"] = raw
    data["is_st"] = 0.0
    report = {"raw_nonzero_rows": int(non_zero.sum()), "first_raw_nonzero": first,
              "note": "基金不存在风险警示；此字段为数据源填充缺陷，按 0 处理，原值保留在 is_st_raw。"}
    return data, report


def _sina_code(symbol: str) -> str:
    """``513770`` -> ``sh513770``. Sina uses the same exchange split as BaoStock."""
    return _provider_code(symbol).replace(".", "")


def _query_raw_sina(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Sina's unadjusted bars for a fund, in the shape ``_query_raw`` returns.

    No adjustment is requested, matching the BaoStock path: a fund's split has
    to stay visible in the series for :func:`correct_corporate_actions` to find
    it. Asking Sina for a forward-adjusted series would hide the very step that
    repair exists to detect.

    Three fields BaoStock supplies are absent and stay absent — ``amount``,
    ``turnover`` and ``pctChg`` — because Sina does not publish them for this
    endpoint. ``tradestatus`` is rebuilt the same way :mod:`quant_stock.data`
    does it: Sina returns only sessions that traded, so a missing session
    inside the stored window is a halt.

    ``preclose`` is the one field that must be reconstructed carefully rather
    than copied from the previous row's close. A split restates the reference
    price: 513770 closed at 1.178 on 2025-08-29 and its 2025-09-01 preclose was
    0.589, because the share count doubled overnight. :func:`correct_corporate_actions`
    detects a split by exactly that ratio, so defining ``preclose`` as
    ``close.shift(1)`` makes the ratio identically 1 and the detector can never
    fire — which is how a -49% day reached the stored series during the 2026-10
    migration to Sina. Sina's factor table carries the missing piece in its
    ``share`` column (``s`` in the raw JSON), so the reference price is the
    previous close scaled by the share-count step:

        preclose[t] = close[t-1] * (share[t] / share[t-1])

    ``share`` is normalised to the *newest* date, so it runs 2.0 before 513770's
    1:2 split and 1.0 after; the ratio at the event is 0.5, and 1.178 * 0.5 is
    the 0.589 BaoStock published as that day's preclose to the cent.

    The step is computed over the whole series *before* trimming to the request
    window. Trimming first would blank the window's first row and, worse, hide a
    split that fell on that row, since there would be no earlier row to shift.
    """
    from . import sina as sina_source

    pair = sina_source.fetch_pair(_sina_code(symbol)).sort_values("date").reset_index(drop=True)
    share = pair["share"] if "share" in pair else pd.Series(1.0, index=pair.index)
    step = share / share.shift(1)
    bars = pair.copy()
    bars["preclose"] = bars["close"].shift(1) * step
    bars = bars[(bars["date"] >= pd.Timestamp(start_date))
                & (bars["date"] <= pd.Timestamp(end_date))].copy()
    if bars.empty:
        raise ETFError(f"新浪没有返回 {symbol} 在 {start_date} 至 {end_date} 的日线。")
    bars = bars.sort_values("date").reset_index(drop=True)
    bars["tradestatus"] = 1.0
    bars["symbol"] = normalize_symbol(symbol)
    # ``fetch_pair`` also carries the adjusted prices and the working columns
    # the factor lookup needs. They are not part of a fund's stored schema and
    # ``download`` writes the frame as-is, so drop them here rather than
    # trusting every later step to ignore them.
    keep = ["date", "open", "high", "low", "close", "volume", "preclose",
            "tradestatus", "symbol"]
    return bars[keep]


def _query_raw(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    code = _provider_code(symbol)
    start = pd.to_datetime(start_date).strftime("%Y-%m-%d")
    end = pd.to_datetime(end_date).strftime("%Y-%m-%d")
    # Adjustment is requested as "none" on purpose: for a fund the provider
    # returns the same numbers for every flag, and asking for an adjusted series
    # that is silently unadjusted hides the split instead of revealing it.
    frame = result_frame(bs.query_history_k_data_plus(
        code, _ETF_FIELDS, start_date=start, end_date=end, frequency="d", adjustflag="3"))
    if frame.empty:
        raise ETFError(f"数据源没有返回 {code} 在 {start} 至 {end} 的日线。")
    return frame


def download(symbol: str, start_date: str = "20200101", end_date: str = "today",
             output_dir: Path = ETF_RAW_DIR, provider: str = "baostock") -> dict:
    """Fetch one fund, repair both provider defects, and store the result.

    ``provider="sina"`` exists because BaoStock's free endpoint was blacklisted
    on 2026-10-29 and answers every login with ``10001011``. Sina carries all
    six funds in :data:`KNOWN_FUNDS` through the current session.

    The two repairs are provider-independent, which is why the Sina path is not
    a separate code path below them: both read only ``close``, ``preclose`` and
    ``is_st`` from the frame. Sina supplies no ``is_st`` at all, so
    :func:`sanitize_risk_warning` finds nothing non-zero and correctly reports
    zero overrides — a fund has no risk-warning state to correct.
    """
    code = normalize_symbol(symbol)
    if end_date.lower() == "today":
        end_date = datetime.now(SHANGHAI).strftime("%Y%m%d")
    if provider == "sina":
        # The type check BaoStock answers over the network is a static fact for
        # a fund family, and ``KNOWN_FUNDS`` is the list this module already
        # treats as authoritative for names. Refusing an unknown code here keeps
        # the "a stock must not enter the fund track" guarantee without a round
        # trip to a provider that no longer answers.
        if not is_fund(code):
            raise ETFError(f"{code} 不属于基金代码段（15/16/50/51/56/58 开头），"
                           f"股票请走研究队列，不要放进 ETF 轨道。")
        raw = _query_raw_sina(code, start_date, end_date)
        meta = {"code": code, "name": KNOWN_FUNDS.get(code), "ipo_date": None,
                "out_date": None, "provider_type": "5", "is_fund": True}
    else:
        login = bs.login()
        if login.error_code != "0":
            raise ConnectionError(f"BaoStock login failed: {login.error_code} {login.error_msg}")
        _configure_socket_timeout()
        try:
            meta = _describe_fund_logged(code)
            if not meta["is_fund"]:
                raise ETFError(f"{code} 在数据源中的类型是 {meta['provider_type']}，不是基金；"
                               f"股票请走研究队列，不要放进 ETF 轨道。")
            raw = _query_raw(code, start_date, end_date)
        finally:
            _close_baostock_session()
    frame = raw.rename(columns={"turn": "turnover", "pctChg": "pct_change_reported",
                                "isST": "is_st"}).copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in ("tradestatus", "turnover", "amount", "pct_change_reported"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["symbol"] = code
    if "is_st" not in frame:
        # Sina publishes no risk-warning field. Absent is not zero, so the
        # column is added as NaN and ``sanitize_risk_warning`` overrides it to
        # 0 — the correct state for a fund, and it records that nothing was
        # actually present to correct.
        frame["is_st"] = np.nan
    # Keep the provider's own prices before the repair. ``execution`` needs an
    # uncleaned opening price and preclose to judge limit moves, and it uses
    # the ratio adjusted/raw as a share-count factor — which is exactly what a
    # split is. Storing only the corrected series would make a 1:2 split look
    # like a -50% overnight crash to the simulator.
    for column in _PRICE_COLUMNS:
        if column in frame:
            frame[f"raw_{column}"] = pd.to_numeric(frame[column], errors="coerce")
    frame, events = correct_corporate_actions(frame)
    # ``attrs`` does not survive every downstream pandas operation, so take the
    # factor now rather than trusting it to still be on the frame at save time.
    adjustment = float(frame.attrs.get("cumulative_adjustment", 1.0))
    frame, risk = sanitize_risk_warning(frame)
    frame["provider"] = provider
    # No adjusted column exists for a fund; say so explicitly rather than
    # writing a copy of the raw price under an `open` name that implies
    # otherwise. The corrected series is what a backtest should read.
    frame["adjust"] = "corporate_action_ratio"
    frame["downloaded_at"] = _utc_now()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{code}_daily.parquet"
    previous_snapshot = _archive_if_changed(path, frame)
    temporary = output_dir / f".{code}_daily.tmp.parquet"
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)

    # Correctness invariant: the provider's reported change equals
    # close/preclose-1 by construction, so this checks that the arithmetic
    # survived rather than that the repair is right. What actually proves the
    # repair is `remaining_breaks`: after adjustment, preclose must equal the
    # previous corrected close on every row but the first.
    computed = (frame["close"] / frame["preclose"] - 1) * 100
    # This comparison only means something when the vendor reports its own
    # change figure: it catches arithmetic that broke while the frames were
    # being rebuilt. Sina publishes no such column, and computing one from the
    # same close/preclose pair and then comparing it to itself would be a check
    # that cannot fail — worse than reporting that it was not run.
    if "pct_change_reported" in frame:
        discrepancy = (computed - pd.to_numeric(frame["pct_change_reported"], errors="coerce")).abs()
        max_discrepancy = float(discrepancy.max() * 100) if len(discrepancy) else 0.0
    else:
        max_discrepancy = None
    continuity = (frame["preclose"] / frame["close"].shift(1) - 1).abs()
    remaining_breaks = int(continuity.iloc[1:].gt(1e-9).sum())
    report = {
        "symbol": code, "name": KNOWN_FUNDS.get(code, meta.get("name")), "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(frame), "start": frame["date"].min().strftime("%Y-%m-%d"),
        "end": frame["date"].max().strftime("%Y-%m-%d"),
        "provider_adjustment_effective": False,
        "corporate_actions": events,
        "cumulative_adjustment": adjustment,
        "remaining_breaks": remaining_breaks,
        "max_pct_discrepancy_bp": max_discrepancy,
        "risk_warning_override": risk, "previous_snapshot": previous_snapshot,
        "downloaded_at": frame["downloaded_at"].iloc[0],
    }
    manifest_path = output_dir.parent / "manifest.json"
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists() else {"funds": {}})
    manifest.setdefault("funds", {})[code] = report
    manifest["updated_at"] = _utc_now()
    _write_json(manifest_path, manifest)
    return report


def load(symbol: str, output_dir: Path = ETF_RAW_DIR) -> pd.DataFrame:
    """Read a stored fund series, already continuous and risk-warning free."""
    path = Path(output_dir) / f"{normalize_symbol(symbol)}_daily.parquet"
    if not path.exists():
        raise FileNotFoundError(f"尚未下载 {normalize_symbol(symbol)}；先运行 etf-fetch。")
    return pd.read_parquet(path).sort_values("date").reset_index(drop=True)


def summary(symbol: str, output_dir: Path = ETF_RAW_DIR) -> dict:
    """Descriptive facts about one fund, with no claim about future returns.

    Deliberately descriptive: this module has no model and no cross-section, so
    the only honest numbers it can produce are about what the instrument did and
    how liquid it is — never a score, a rank or a probability.
    """
    frame = load(symbol, output_dir)
    close = pd.to_numeric(frame["close"], errors="coerce")
    amount = pd.to_numeric(frame["amount"], errors="coerce")
    daily = close.pct_change(fill_method=None).dropna()
    drawdown = (close / close.cummax() - 1).min()
    volatility = float(daily.std() * np.sqrt(252)) if len(daily) > 1 else None
    return {
        "symbol": normalize_symbol(symbol), "name": KNOWN_FUNDS.get(normalize_symbol(symbol)),
        "rows": len(frame),
        "start": frame["date"].min().strftime("%Y-%m-%d"),
        "end": frame["date"].max().strftime("%Y-%m-%d"),
        "first_close": float(close.iloc[0]), "last_close": float(close.iloc[-1]),
        "total_price_return": float(close.iloc[-1] / close.iloc[0] - 1),
        "annualized_volatility": volatility,
        "max_drawdown": float(drawdown),
        "mean_daily_amount": float(amount.mean()) if amount.notna().any() else None,
        "median_daily_amount": float(amount.median()) if amount.notna().any() else None,
        "low_liquidity_days": int((amount < 10_000_000).sum()) if amount.notna().any() else None,
        "suspended_days": int((pd.to_numeric(frame["tradestatus"], errors="coerce") != 1).sum()),
        "risk_warning_rows_after_repair": int((pd.to_numeric(frame["is_st"], errors="coerce") != 0).sum()),
        "limitations": [
            "价格收益，不含分红再投资；货币基金式的分红未建模。",
            "ETF 无涨跌停以外的交易限制，但申赎、折溢价与场内流动性未建模。",
            "单标的描述，不构成与其他证券的相对排序，也不是买入建议。",
            "港股通标的受两地交易日历差异影响，A 股休市日可能仍有港股交易。",
        ],
    }
