from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
RESEARCH_DIR = ROOT / "outputs" / "research"
LEGACY_DIR = ROOT / "outputs"
PAPER_DIR = ROOT / "outputs" / "paper"
EXECUTION_DIR = PAPER_DIR / "execution"
MARKET_DIR = ROOT / "outputs" / "market"
EVENTS_DIR = ROOT / "outputs" / "events"
ACCENT = "#79D6B0"
NEUTRAL = "#90A4BA"
DANGER = "#E58A79"
DATE_COLUMNS = ("date", "signal_date", "earliest_execution_date", "planned_exit_date", "start_date", "end_date", "train_start", "train_end", "valid_start", "valid_end", "test_start", "test_end", "eval_start", "eval_end")
LABELS = {
    "symbol": "股票代码", "name": "名称", "horizon": "预测周期（交易日）", "score": "相对强弱分数",
    "rank": "排名", "percentile": "排名分位", "signal_date": "信号日期", "date": "日期",
    "earliest_execution_date": "最早执行日", "status": "状态", "reason": "依据 / 等待原因",
    "raw_close": "实际收盘价（元）", "volatility_20": "20 日波动率", "data_age_days": "数据距今天数",
    "model_name": "模型", "model_version": "模型版本", "experiment_id": "实验编号", "fold_id": "评估区间",
    "selection_score": "研究选择指标", "strategy_total_return_net": "策略累计净收益",
    "benchmark_total_return_net": "基准累计净收益", "strategy_annualized_return_net": "策略年化净收益",
    "strategy_max_drawdown_net": "策略最大回撤", "max_drawdown": "最大回撤", "rank_ic": "排名相关性",
    "mean_rank_ic": "平均排名相关性", "net_return": "策略净收益", "benchmark_net_return": "基准净收益",
    "turnover": "双边换手率", "trading_cost": "交易成本", "holdings": "持仓数量", "start_date": "起始日期",
    "end_date": "结束日期", "train_end": "训练截止", "valid_end": "验证截止", "test_start": "评估开始",
    "test_end": "评估结束", "error": "失败原因", "next_return": "未来收益（事后）", "forward_return": "持有期收益（事后）",
    "target": "相对收益标签（事后）", "quantile": "分数组", "mean_return": "平均未来收益",
    "return_mean": "平均未来收益", "observations": "样本数", "count": "样本数", "generated_at": "生成时间",
    "recorded_at": "记录时间", "entry_date": "计划入场日", "exit_date": "计划退出日", "latest_date": "最新日期",
    "rows": "日线条数", "provider": "来源", "adjust": "复权方式", "file": "数据文件", "sha256": "数据指纹",
    "total_return_net": "累计净收益", "annualized_return_net": "年化净收益", "sharpe": "夏普比率",
    "benchmark_total_return": "基准累计收益", "excess_total_return": "累计超额收益", "fold": "评估区间",
    "mean_turnover": "平均双边换手率", "completed_folds": "完成区间数", "parameters": "参数",
    "is_stale": "信号是否过期", "data_age_sessions": "距最新交易日数",
    "eval_start": "评估开始", "eval_end": "评估结束", "train_start": "训练开始", "valid_start": "验证开始",
    "planned_exit_date": "计划退出日", "n": "股票样本数", "model": "模型类型", "model_kind": "模型类型",
    "research_gate": "研究筛选状态", "realized_return": "到期观察收益", "snapshot_id": "快照编号",
    "execution": "收益口径", "train_rows": "训练记录数", "valid_rows": "验证记录数", "eval_rows": "评估记录数",
    "best_iteration": "早停轮数", "completed_at": "完成时间", "fold_count": "评估区间数",
    "stress_excess_total_return": "高成本下累计超额收益", "strategy_sharpe_no_risk_free": "夏普比率",
    "excess_total_return_net": "相对基准净值增长", "mean_daily_turnover": "平均双边换手率",
    "mean_daily_trading_cost": "平均每日成本", "out_of_sample_sessions": "历史评估交易日数",
    "entry_condition": "入场条件", "invalidation_condition": "失效条件", "train_label_max": "训练标签最晚结束",
    "valid_label_max": "验证标签最晚结束", "stale_valuation_count": "缺失持仓估值次数",
    "signal_context": "模型信号背景", "risk_notes": "风险说明",
    "entry_status": "检查时状态", "entry_reason": "检查依据", "checked_at": "检查时间",
    "paper_quantity": "模拟数量（股）", "paper_execution_price": "模拟成交价（元）",
    "paper_required_cash": "模拟所需现金（元）", "scope": "检查口径",
    "benchmark_stale_valuation_count": "基准缺失持仓估值次数",
    "security_id": "证券标识", "exchange": "交易所", "board": "板块", "rows": "行情行数",
    "inventory_count": "名录记录", "available_count": "已有行情", "eligible_count": "训练资格通过",
    "execution_fields_complete": "成交字段完整", "source": "来源", "source_provider": "数据来源",
    "event_id": "事件编号", "title": "标题", "source_url": "原文链接", "published_at": "公开时间",
    "available_at": "最早可用时间", "analyzed_at": "分析时间", "analysis_status": "分析状态",
    "event_type": "事件类型", "facts_summary": "原文事实", "impact_hypothesis": "AI 影响假设",
    "uncertainty": "不确定性", "model_id": "分析模型", "error": "失败原因",
}
LIMITATION_ZH = {
    "Fixed historical cohort, not the evolving historical HS300 index and not all A shares.": "固定的历史股票队列，不是动态沪深 300，也不代表全 A 股。",
    "Code-order subset is concentrated and does not represent the whole market.": "队列按代码顺序抽取，存在集中偏差，不能代表整个市场。",
    "Provider history has not been independently reconciled with exchange constituent notices.": "历史成员来自数据供应方，尚未逐项与交易所成员公告独立核对。",
    "Delisted names remain selected; missing terminal prices or cash settlement require explicit handling.": "队列保留后来退市的股票；缺少终止价格或现金结算时，相关估值必须保留限制标记。",
    "Reported listing intervals and current exchange lists are not independently verified daily historical membership.": "上市区间与当前交易所名录尚未独立恢复为逐日历史成员。",
    "Code migration mapping and terminal delisting/merger settlement remain unverified.": "历史代码迁移、退市及合并终止结算仍未核实。",
    "File presence and raw-price completeness do not prove executable orders or full date coverage.": "文件存在和实际价格完整，不代表订单可成交或整个历史区间完整。",
    "Eastmoney public prices do not provide verified historical ST/suspension/reference-price fields; these remain unknown.": "东财公开价格不提供已核实的历史风险警示、停牌及参考价字段，这些字段保持未知。",
    "Current downloads and provider revisions cannot be represented as information captured in the historical past.": "今天取得或修订的历史数据，不能冒充过去当时已保存的信息。",
}

st.set_page_config(page_title="量化研究工作台", layout="wide")


def file_stamp(path: Path) -> int:
    return path.stat().st_mtime_ns if path.is_file() else 0


@st.cache_data(show_spinner=False)
def cached_frame(path: str, stamp: int) -> pd.DataFrame:
    source = Path(path)
    if not stamp:
        return pd.DataFrame()
    frame = pd.read_parquet(source) if source.suffix == ".parquet" else pd.read_csv(source, dtype={"symbol": str})
    if "symbol" in frame:
        frame["symbol"] = frame["symbol"].astype(str).str.replace(r"^.*\.", "", regex=True).str.zfill(6)
    for column in DATE_COLUMNS:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame


@st.cache_data(show_spinner=False)
def cached_json(path: str, stamp: int) -> dict:
    if not stamp:
        return {}
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {"records": value}


def read_frame(path: Path) -> pd.DataFrame:
    try:
        return cached_frame(str(path), file_stamp(path)).copy()
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.warning(f"暂时无法读取 {path.name}：{exc}。文件可能正在更新，完成后点击“刷新结果”。")
        return pd.DataFrame()


def read_json(path: Path) -> dict:
    try:
        return cached_json(str(path), file_stamp(path))
    except (OSError, ValueError) as exc:
        st.warning(f"暂时无法读取 {path.name}：{exc}。更新完成后刷新结果。")
        return {}


def message_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def readable_message(value: object) -> str:
    text = str(value)
    if text.startswith("Missing selected daily files: "):
        return "缺少已选股票的日线文件：" + text.split(": ", 1)[1]
    return LIMITATION_ZH.get(text, text)


def gate_view(value: object) -> tuple[dict, bool, str]:
    """Three states, because two of them mean opposite things for the reader.

    ``insufficient_data`` says the numbers cannot be computed yet (a data or
    bookkeeping problem). ``failed`` says they were computed and did not clear
    the bar (a result). Collapsing both into "数据不足" told the reader to wait
    for a fix that would not change the verdict, and hid the actual criterion
    that failed. ``passed`` likewise overstates: it is a historical screen, not
    forward validation, so its label says so.
    """
    detail = value if isinstance(value, dict) else {"status": value}
    status = str(detail.get("status", "insufficient_data"))
    passed = status in ("passed", "pass", "通过", "已通过")
    if passed:
        label = "历史筛选通过（待前瞻验证）"
    elif status in ("insufficient_data", "数据不足", "unknown", "None"):
        label = "数据不足"
    else:
        label = "未通过研究筛选"
    return detail, passed, label


def now_shanghai() -> datetime:
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def refresh_candidate_freshness(frame: pd.DataFrame, calendar: pd.DataFrame, clock: datetime) -> tuple[pd.DataFrame, dict]:
    """Recheck time at every render; CSV age flags are only a generation snapshot."""
    result = frame.copy()
    if result.empty:
        return result, {"ready": False, "message": "暂无候选记录。"}
    if "status" not in result:
        result["status"] = "等待"
    if "reason" not in result:
        result["reason"] = ""
    else:
        result["reason"] = result["reason"].fillna("").astype(str)
    generated_stale = result.get("is_stale", pd.Series(False, index=result.index)).astype(str).str.lower().isin(["true", "1", "1.0", "yes"])
    result["data_age_sessions"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["is_stale"] = generated_stale
    local_clock = clock.astimezone(ZoneInfo("Asia/Shanghai"))
    today = pd.Timestamp(local_clock.date())
    completed_by = today - (pd.Timedelta(days=1) if local_clock.hour < 16 else pd.Timedelta(0))

    def wait_for_confirmation(message: str) -> tuple[pd.DataFrame, dict]:
        active = result["status"].isin(["研究候选", "条件满足", "满足条件", "买入"])
        result.loc[active, "status"] = "等待"
        result.loc[:, "reason"] = result["reason"].str.cat(pd.Series(message, index=result.index), sep="；")
        result.loc[generated_stale, "status"] = "失效"
        return result, {"ready": False, "message": message, "calendar_confirmed": False}

    if "signal_date" not in result or result["signal_date"].isna().any():
        return wait_for_confirmation("信号日期缺失，请重新生成候选后核对。")
    if calendar.empty or not {"date", "is_trading_day"}.issubset(calendar.columns):
        return wait_for_confirmation("交易日历不足，无法确认当前信号时效；请更新日历与预测。")
    day_rows = calendar.dropna(subset=["date"]).copy()
    day_rows["date"] = pd.to_datetime(day_rows["date"], errors="coerce").dt.normalize()
    signals = pd.to_datetime(result["signal_date"], errors="coerce").dt.normalize()
    available_days = pd.DatetimeIndex(day_rows["date"].dropna().unique()).sort_values()
    needed_days = pd.date_range(min(signals.min(), completed_by), today, freq="D")
    if not len(available_days) or len(needed_days.difference(available_days)):
        return wait_for_confirmation("交易日历尚未完整覆盖今天，当前信号保持等待，请更新后核对。")
    trading = pd.DatetimeIndex(day_rows.loc[day_rows["is_trading_day"].astype(str).str.lower().isin(["1", "1.0", "true"]), "date"].dropna().unique()).sort_values()
    known = trading[trading <= completed_by]
    if not len(known):
        return wait_for_confirmation("日历中没有最近已完成交易日，当前信号保持等待。")
    completed = pd.Timestamp(known.max())
    invalid = ~signals.isin(trading) | (signals > completed)
    result.loc[invalid, "status"] = "等待"
    result.loc[invalid, "reason"] = result.loc[invalid, "reason"] + "；信号不属于已确认完成的交易日，请重新生成。"
    for index, signal_date in signals.items():
        if invalid.loc[index]:
            continue
        age = int(((known > signal_date) & (known <= completed)).sum())
        result.loc[index, "data_age_sessions"] = age
        if age > 0 or generated_stale.loc[index]:
            result.loc[index, "is_stale"] = True
            result.loc[index, "status"] = "失效"
            result.loc[index, "reason"] += f"；页面时效校验：已落后 {age} 个完成交易日，先更新行情和预测。"
    stale = result["is_stale"].astype(bool)
    ready = bool(not invalid.any() and not stale.any())
    message = (f"时效按页面打开时间重新计算，最近已完成交易日为 {completed:%Y-%m-%d}。" if ready
               else f"最近已完成交易日为 {completed:%Y-%m-%d}；过期信号已失效，未确认的信号保持等待。")
    return result, {"ready": ready, "message": message, "calendar_confirmed": True, "latest_completed_date": completed}


def percent(value: object, digits: int = 1) -> str:
    try:
        return "—" if pd.isna(value) else f"{float(value):.{digits}%}"
    except (TypeError, ValueError):
        return "—"


def number(value: object, digits: int = 2) -> str:
    try:
        return "—" if pd.isna(value) else f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def display_table(frame: pd.DataFrame, columns: list[str] | None = None, height: int | str = "auto") -> None:
    available = [column for column in columns or frame.columns if column in frame]
    shown = frame[available].copy()
    for column in shown:
        if pd.api.types.is_datetime64_any_dtype(shown[column]):
            shown[column] = shown[column].dt.strftime("%Y-%m-%d").fillna("待确认")
        elif any(term in column for term in ("return", "drawdown", "volatility", "turnover", "trading_cost")) and pd.api.types.is_numeric_dtype(shown[column]):
            shown[column] = shown[column].map(percent)
        elif column in ("score", "rank_ic", "mean_rank_ic", "selection_score"):
            shown[column] = shown[column].map(lambda value: number(value, 4))
    st.dataframe(shown.rename(columns=LABELS), hide_index=True, width="stretch", height=height)


def chart_layout(fig: go.Figure, title: str, height: int = 370) -> go.Figure:
    fig.update_layout(title=title, template="plotly_dark", height=height, hovermode="x unified", margin={"l": 12, "r": 12, "t": 58, "b": 12}, legend={"orientation": "h", "y": 1.14}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def research_command() -> None:
    st.code(".\\.venv\\Scripts\\python.exe -m quant_stock research", language="powershell")


def metrics(values: pd.Series) -> dict:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return {"total": None, "annual": None, "drawdown": None, "sharpe": None}
    equity = (1 + values).cumprod()
    vol = values.std(ddof=1)
    drawdown = equity / pd.concat([pd.Series([1.0]), equity], ignore_index=True).cummax().iloc[1:].set_axis(equity.index) - 1
    return {"total": equity.iloc[-1] - 1, "annual": equity.iloc[-1] ** (252 / len(values)) - 1 if equity.iloc[-1] > 0 else None, "drawdown": drawdown.min(), "sharpe": values.mean() / vol * 252**0.5 if len(values) > 1 and vol > 0 else None}


def experiment_filter(frame: pd.DataFrame, selected: str | None) -> pd.DataFrame:
    if selected and "experiment_id" in frame:
        return frame.loc[frame["experiment_id"].astype(str) == selected].copy()
    return frame.copy()


def experiment_frame(experiments: pd.DataFrame, selected: str | None, filename: str, main_frame: pd.DataFrame) -> pd.DataFrame:
    """Read only the chosen artifact; never substitute another experiment."""
    selected_rows = experiment_filter(experiments, selected)
    if selected and not selected_rows.empty and "artifact_dir" in selected_rows:
        value = selected_rows["artifact_dir"].iloc[0]
        if pd.notna(value):
            artifact = Path(str(value)).resolve()
            if artifact.is_relative_to(RESEARCH_DIR.resolve()):
                frame = read_frame(artifact / filename)
                if not frame.empty:
                    return experiment_filter(frame, selected)
    # The aggregate files represent only summary.selected_experiment. An absent
    # artifact for any other choice is missing data, not the main experiment.
    if selected == summary.get("selected_experiment"):
        return experiment_filter(main_frame, selected)
    return pd.DataFrame()


def regraded_choice(artifact: Path, choice: dict) -> dict:
    """Grade a completed experiment with the current rule, not the stored verdict.

    ``result.json`` freezes the gate as it was when the run finished. The
    screening rule has since changed (the data-quality blocker moved off
    ``stale_valuation_count``), so the stored verdict no longer matches what
    today's code would say — 9 of 12 experiments read ``insufficient_data``
    there while the current rule calls them ``failed``, and the page then told
    the reader to wait for a data fix that would never change the answer.

    Re-grading is a change of grading code, not a new run: it consumes no
    budget and touches no artifact. A field the old artifact never stored is
    reported as unverified rather than assumed to pass.
    """
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from quant_stock.research import research_gate

    folds_path = artifact / "fold_metrics.csv"
    if not folds_path.exists():
        return choice
    stored = read_json(artifact / "result.json")
    quality = read_json(RESEARCH_DIR / "quality.json") or summary.get("data_quality", {})
    try:
        graded = research_gate(stored, quality, read_frame(folds_path))
    except Exception:
        return choice
    unverified = [name for name in ("unsettled_valuation_count", "benchmark_unsettled_valuation_count")
                  if name not in stored]
    graded["note"] = str(graded.get("note", ""))
    graded["regraded"] = True
    graded["unverified_inputs"] = unverified
    return {**choice, "gate": graded}


def experiment_detail(experiments: pd.DataFrame, selected: str | None) -> dict:
    rows = experiment_filter(experiments, selected)
    if selected and not rows.empty and "artifact_dir" in rows:
        value = rows["artifact_dir"].iloc[0]
        if pd.notna(value):
            artifact = Path(str(value)).resolve()
            if artifact.is_relative_to(RESEARCH_DIR.resolve()):
                detail = read_json(artifact / "result.json")
                if detail.get("experiment_id") == selected:
                    return regraded_choice(artifact, detail)
    for choice in summary.get("selected_by_horizon", {}).values():
        if choice.get("experiment_id") == selected:
            return choice
    if selected == summary.get("selected_experiment"):
        return {**summary.get("metrics", {}), "gate": summary.get("research_gate", {})}
    return {}


def date_filter(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    if frame.empty or "date" not in frame or frame["date"].dropna().empty:
        return frame
    lo, hi = frame["date"].min().date(), frame["date"].max().date()
    chosen = st.date_input("查看日期范围", value=(lo, hi), min_value=lo, max_value=hi, key=key)
    chosen = chosen if isinstance(chosen, tuple) else (chosen,)
    if not chosen:
        return frame
    return frame.loc[frame["date"].between(pd.Timestamp(chosen[0]), pd.Timestamp(chosen[-1]))].copy()


def horizon_filter(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    if frame.empty or "horizon" not in frame:
        return frame
    horizons = sorted(frame["horizon"].dropna().unique())
    if not horizons:
        return frame
    value = st.selectbox("预测周期", horizons, format_func=lambda value: f"{int(value)} 个交易日", key=key)
    return frame.loc[frame["horizon"] == value].copy()


def phase2_status(value: object) -> str:
    return {
        "pending": "待分析", "queued": "待分析", "analyzed": "已分析", "completed": "已完成",
        "failed": "失败", "rate_limited": "额度或频率受限", "quota_exceeded": "额度不足，等待恢复",
        "running": "处理中", "not_started": "尚未开始", "ready": "准备就绪",
        "partial": "部分完成", "incomplete": "覆盖不完整", "insufficient_data": "数据不足",
        "partial_coverage": "行情覆盖不完整", "available": "事件库可读取", "not_checked": "尚未检查",
        "completed_signal_research": "研究模型拟合已完成", "training": "训练中",
        "chatgpt_authenticated": "ChatGPT 订阅登录已确认", "chatgpt": "ChatGPT 订阅登录",
        "chatgpt_confirmed": "ChatGPT 订阅登录已确认",
        "prepared": "已准备", "catalog_ready": "证券清单已准备", "coverage_incomplete": "行情覆盖未完成",
        "pending_analysis": "待分析", "auth_failed": "订阅登录待确认", "quota_limited": "额度不足，等待恢复",
        "inventory_prepared_coverage_incomplete": "证券名录已准备，行情覆盖未完成",
        "source_unavailable": "数据源暂不可用", "cached_master": "使用已保存名录",
        "refreshed_master": "名录已更新", "refresh_failed_cached_master_used": "更新失败，保留已有名录",
        "research_only": "仅供研究", "研究观察": "研究观察",
    }.get(str(value), str(value) if value is not None else "未记录")


def record_list(value: object) -> list[dict]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [{"exchange": key, **(item if isinstance(item, dict) else {"available_count": item})}
                for key, item in value.items()]
    return []


def market_coverage_table(coverage: dict, inventory: dict) -> pd.DataFrame:
    """Never substitute inventory size for verified download or training coverage."""
    actual = record_list(coverage.get("by_exchange", coverage.get("exchanges", [])))
    source = record_list(inventory.get("exchanges", []))
    rows = []
    for exchange, name in (("SSE", "上交所"), ("SZSE", "深交所"), ("BSE", "北交所")):
        detail = next((item for item in actual if str(item.get("exchange", "")).upper() == exchange), {})
        fallback = next((item for item in source if str(item.get("exchange", "")).upper() == exchange), {})
        candidate = detail.get("inventory_count", detail.get("candidate_securities", detail.get("total", fallback.get("candidate_securities"))))
        available = detail.get("available_count", detail.get("downloaded", detail.get("local_daily_files_present")))
        eligible = detail.get("eligible_count")
        execution_complete = detail.get("execution_complete_count")
        rows.append({"交易所": name, "名录候选记录": number(candidate, 0) if candidate is not None else "未记录",
                     "已保存行情": number(available, 0) if available is not None else "尚未核验",
                     "成交字段完整": number(execution_complete, 0) if execution_complete is not None else "尚未核验",
                     "训练资格通过": number(eligible, 0) if eligible is not None else "尚未核验",
                     "全市场覆盖核验": "已核验" if detail.get("coverage_verified") is True else "未完成"})
    return pd.DataFrame(rows)


def safe_event_detail(event_id: str) -> dict:
    base = (EVENTS_DIR / "events").resolve()
    target = (base / f"{event_id}.json").resolve()
    return read_json(target) if target.is_relative_to(base) else {}


def event_text(value: object) -> str:
    if value is None:
        return "未记录"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    if pd.isna(value):
        return "未记录"
    return str(value)


summary = read_json(RESEARCH_DIR / "summary.json")
quality = read_json(RESEARCH_DIR / "quality.json")
gate, gate_passed, gate_label = gate_view(summary.get("research_gate", {}))
raw_files = sorted(RAW_DIR.glob("*_daily.parquet"))

st.sidebar.title("量化研究工作台")
page = st.sidebar.radio("研究页面", ["最新候选", "组合回测", "实验与分期", "信号检验", "行情与数据", "前瞻记录", "全市场准备", "AI事件"], label_visibility="collapsed")
if st.sidebar.button("刷新结果", width="stretch"):
    st.cache_data.clear()
    st.rerun()
st.sidebar.caption("读取本地研究产物，文件更新后自动重新加载。")
st.sidebar.divider()
st.sidebar.write(f"主要研究状态：{gate_label}")
st.sidebar.caption("不同预测周期分别评估，具体以当前页面为准。")
if summary.get("generated_at"):
    st.sidebar.caption(f"生成时间：{summary['generated_at']}")
if summary.get("model_version"):
    st.sidebar.caption(f"模型版本：{summary['model_version']}")
st.sidebar.caption("交易周期以交易日计；相对分数不等于上涨概率。")

st.title(page)
st.caption("A 股日线研究 · 收盘后生成信号 · 后续可成交时点执行")

if page == "最新候选":
    st.write("先核对数据日期和研究状态，再查看候选的执行条件。")
    candidates = read_frame(RESEARCH_DIR / "latest_candidates.csv")
    current_clock = now_shanghai()
    freshness = {"ready": False, "message": "暂无候选记录。"}
    if not candidates.empty:
        candidates = horizon_filter(candidates, "candidate_horizon")
        candidates, freshness = refresh_candidate_freshness(candidates, read_frame(ROOT / "data" / "calendar.csv"), current_clock)
        if "horizon" in candidates and not candidates.empty:
            selected_horizon = str(int(candidates["horizon"].iloc[0]))
            choice = summary.get("selected_by_horizon", {}).get(selected_horizon, {})
            gate, gate_passed, gate_label = gate_view(choice.get("gate", gate))
        if "research_gate" in candidates and not candidates.empty:
            # The candidate file is regenerated by predict and can have fresher
            # quality checks than the historical experiment summary.
            statuses = set(candidates["research_gate"].dropna().astype(str))
            if statuses and not statuses.issubset({"passed", "pass", "通过", "已通过"}):
                current_status = "insufficient_data" if "insufficient_data" in statuses else "failed"
                gate = {**gate, "status": current_status, "reasons": message_list(gate.get("reasons")) + ["当前候选尚未通过最新的数据与研究筛选检查。"]}
                gate, gate_passed, gate_label = gate_view(gate)
    reasons = message_list(gate.get("reasons"))
    if not summary:
        st.info("还没有新版研究结果。运行训练与滚动评估后，这里会显示最新交易日的候选。")
        research_command()
    elif gate_passed and freshness["ready"]:
        st.success("已通过当前研究筛选。未来表现仍需前瞻记录验证。")
    elif gate_passed:
        st.warning("历史研究筛选曾通过，但当前信号时效尚未通过；请按表格中的等待或失效状态处理。")
    else:
        st.warning(f"{gate_label}：当前列表用于研究观察，买入状态保持等待。")
    for reason in reasons[:6]:
        st.write(f"• {reason}")
    if candidates.empty:
        st.info("暂无候选记录。页面会在研究命令完成后加载结果；没有合格机会时显示等待。")
    else:
        if "signal_date" in candidates and candidates["signal_date"].notna().any():
            last = candidates["signal_date"].max()
            age = (current_clock.date() - last.date()).days
            st.write(f"信号截至 **{last:%Y-%m-%d}** · 距今天 {age} 个自然日")
            st.caption(freshness["message"])
            if "data_age_sessions" in candidates:
                session_age = pd.to_numeric(candidates["data_age_sessions"], errors="coerce").max()
                if pd.notna(session_age):
                    st.caption(f"交易日历校验：数据距离最新交易日 {int(session_age)} 个交易日。")
        if not gate_passed:
            if "status" not in candidates:
                candidates["status"] = "等待"
            candidates.loc[candidates["status"].isin(["条件满足", "满足条件", "买入", "研究候选"]), "status"] = "等待"
        candidates = candidates.sort_values("rank") if "rank" in candidates else candidates.sort_values("score", ascending=False) if "score" in candidates else candidates
        count = st.slider("显示候选数量", 5, 50, 15, 5)
        display_table(candidates.head(count), ["rank", "symbol", "name", "status", "score", "signal_date", "earliest_execution_date", "raw_close", "volatility_20", "reason"], height=450)
        st.caption("实际收盘价仅为已知行情，复权历史价不作为买入报价。最早执行日不代表一定能够成交。")
        with st.expander("查看候选详情与版本"):
            symbols = candidates["symbol"].dropna().unique().tolist() if "symbol" in candidates else []
            if symbols:
                selected = st.selectbox("候选股票", symbols, key="candidate_detail")
                detail = candidates.loc[candidates["symbol"] == selected]
                for field in ("signal_context", "risk_notes", "entry_condition", "invalidation_condition"):
                    if field in detail and detail[field].notna().any():
                        st.write(f"**{LABELS[field]}**")
                        st.write(str(detail[field].dropna().iloc[0]))
                display_table(detail, ["symbol", "name", "horizon", "status", "score", "rank", "signal_date", "earliest_execution_date", "planned_exit_date", "entry_condition", "invalidation_condition", "reason", "model_name", "model_version", "data_age_sessions", "research_gate"])
        st.download_button("下载当前周期候选", candidates.to_csv(index=False).encode("utf-8-sig"), file_name="研究候选.csv", mime="text/csv")
        with st.expander("查看模拟开盘条件检查"):
            checks = read_frame(RESEARCH_DIR / "entry_checks.csv")
            if "horizon" in checks and "horizon" in candidates:
                checks = checks.loc[checks["horizon"].eq(candidates["horizon"].iloc[0])].copy()
            if checks.empty:
                st.write("尚无该周期的模拟开盘检查。执行日行情可用后，可核对冻结信号的条件。")
            else:
                checked = pd.to_datetime(checks.get("checked_at", pd.Series(dtype=str)), utc=True, errors="coerce").max()
                if pd.isna(checked) or checked.tz_convert("Asia/Shanghai").date() < current_clock.date():
                    st.info("以下是历史条件检查，状态仅对应当时的检查时间，不能代表当前仍可买入。")
                else:
                    st.caption("状态对应表中检查时间；后续价格或交易状态变化需要重新检查。")
                display_table(checks, ["symbol", "name", "signal_date", "earliest_execution_date", "entry_status", "entry_reason", "checked_at", "paper_quantity", "paper_execution_price", "paper_required_cash", "scope"])
                st.caption("模拟数量使用研究账户假设，不代表真实持仓或真实订单；检查不会改写原始候选和前瞻快照。")
            st.code(".\\.venv\\Scripts\\python.exe -m quant_stock check-entry", language="powershell")
    with st.expander("如何读这个页面"):
        st.write("模型分数用于比较股票的相对强弱，不表示获利概率。执行条件、数据时效、交易状态和风险限制需要同时满足；达不到条件时保持等待。")
        st.write("研究筛选尚未通过时，列表只用于观察。模型特征解释描述模型依据，不代表价格变化的因果关系。")

elif page == "组合回测":
    main_returns = read_frame(RESEARCH_DIR / "daily_returns.csv")
    experiments = read_frame(RESEARCH_DIR / "experiments.csv")
    completed = experiments.loc[experiments["status"].eq("completed")] if "status" in experiments else experiments
    options = completed["experiment_id"].dropna().astype(str).unique().tolist() if "experiment_id" in completed else []
    if not options and "experiment_id" in main_returns:
        options = main_returns["experiment_id"].dropna().astype(str).unique().tolist()
    selected = None
    if options:
        # Open on the best experiment by net excess, not on summary.metrics:
        # run_research hardcodes its "main" to the 5-day run, so the primary
        # label pointed at lightgbm31_h5 (+1.7%, −35% drawdown) while the only
        # candidate worth forward validation is lightgbm15_h10 (+24.8%, −25%).
        # Ranking is by the same net excess the research plan selects on.
        preferred = summary.get("selected_experiment")
        if "excess_total_return" in completed:
            ranked = completed.dropna(subset=["excess_total_return"])
            if not ranked.empty:
                preferred = str(ranked.loc[ranked["excess_total_return"].idxmax(), "experiment_id"])
        selected = st.selectbox("回测实验", options, index=options.index(preferred) if preferred in options else 0, key="backtest_experiment")
        returns = experiment_frame(completed, selected, "daily_returns.csv", main_returns)
    else:
        returns = main_returns
    legacy = False
    if not options and returns.empty and (LEGACY_DIR / "daily_returns.csv").exists():
        returns = read_frame(LEGACY_DIR / "daily_returns.csv")
        legacy = True
        st.warning("以下是旧版演示回测，存在成交时点与股票池限制，不能作为新版策略验证结果。")
    if returns.empty:
        st.info("所选实验尚无可读取的组合回测，请核对完整研究产物；页面不会代入其他实验的结果。" if selected else "还没有组合回测。完成研究命令后，可查看策略与相同成本假设下的基准。")
        research_command()
    elif "net_return" not in returns or "date" not in returns:
        st.warning("回测文件缺少日期或净收益字段，请重新生成完整研究结果。")
    else:
        returns = date_filter(experiment_filter(returns, selected), "backtest_dates").sort_values("date")
        if not legacy:
            detail = experiment_detail(experiments, selected)
            detail_gate, detail_passed, detail_label = gate_view(detail.get("gate", {}))
            if not detail_passed:
                st.warning(f"{detail_label}：这条历史净值仅供研究比较，不能作为已验证的买入依据。")
                for reason in message_list(detail_gate.get("reasons"))[:5]:
                    st.write("• " + readable_message(reason))
            benchmark_stale = pd.to_numeric(pd.Series([detail.get("benchmark_stale_valuation_count", 0)]), errors="coerce").fillna(0).iloc[0]
            if benchmark_stale > 0:
                st.warning(f"等权基准存在 {int(benchmark_stale)} 次持仓估值缺失，模拟沿用上次价格。退市回收等未完成结算，基准净值及超额收益不能视为可实盘复现。")
        values = metrics(returns["net_return"])
        cols = st.columns(4)
        cols[0].metric("累计净收益", percent(values["total"]))
        cols[1].metric("年化净收益", percent(values["annual"]))
        cols[2].metric("最大回撤", percent(values["drawdown"]))
        cols[3].metric("夏普比率（无风险利率设为零）", number(values["sharpe"]))
        if returns.empty:
            st.info("所选日期范围没有回测记录。")
        else:
            equity = (1 + returns["net_return"]).cumprod()
            fig = go.Figure(go.Scatter(x=returns["date"], y=equity, name="策略（扣成本）", line={"color": ACCENT, "width": 2.5}))
            bench_col = next((column for column in ("benchmark_net_return", "universe_equal_weight_return", "benchmark_return") if column in returns), None)
            if bench_col:
                fig.add_trace(go.Scatter(x=returns["date"], y=(1 + returns[bench_col]).cumprod(), name="股票池等权（毛收益）" if legacy else "基准（扣成本）", line={"color": NEUTRAL}))
            chart_layout(fig, "历史评估净值 · 收益按执行区间记账")
            fig.update_yaxes(title_text="净值（区间起始为 1）")
            st.plotly_chart(fig, width="stretch")
            drawdown = equity / pd.concat([pd.Series([1.0]), equity], ignore_index=True).cummax().iloc[1:].set_axis(equity.index) - 1
            fig = go.Figure(go.Scatter(x=returns["date"], y=drawdown, name="回撤", fill="tozeroy", line={"color": DANGER}))
            chart_layout(fig, "组合回撤", 250)
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
            st.subheader("最近执行区间")
            display_table(returns.tail(15), ["date", "net_return", bench_col, "turnover", "trading_cost", "holdings"])
            st.caption("不同实验可能使用不同持有和调仓周期。历史评估包括已查看过的研究区间；未见样本需由冻结后的前瞻记录提供。")

elif page == "实验与分期":
    experiments = read_frame(RESEARCH_DIR / "experiments.csv")
    folds = read_frame(RESEARCH_DIR / "fold_metrics.csv")
    if experiments.empty:
        st.info("尚未生成实验比较。每组模型、预测周期和交易规则都应记录，失败实验也保留。")
        research_command()
    else:
        st.write("比较滚动区间的一致性、扣费后收益、回撤和换手。单个最高收益不足以证明策略有效。")
        display_table(experiments, ["experiment_id", "model_name", "horizon", "status", "fold_count", "strategy_total_return_net", "benchmark_total_return_net", "excess_total_return", "strategy_max_drawdown_net", "rank_ic", "strategy_sharpe_no_risk_free", "mean_daily_turnover", "stress_excess_total_return", "benchmark_stale_valuation_count", "error"])
        st.download_button("下载实验记录", experiments.to_csv(index=False).encode("utf-8-sig"), "实验记录.csv", "text/csv")
    selected_fold = None
    if not folds.empty:
        st.subheader("分期验证")
        selected = None
        if "experiment_id" in folds:
            options = folds["experiment_id"].dropna().astype(str).unique().tolist()
            if options:
                selected = st.selectbox("选择实验", options, key="fold_experiment")
                selected_fold = selected
        folds = experiment_filter(folds, selected)
        display_table(folds, ["fold_id", "fold", "train_start", "train_end", "valid_start", "valid_end", "eval_start", "eval_end", "strategy_total_return_net", "benchmark_total_return_net", "excess_total_return", "max_drawdown", "rank_ic"])
        with st.expander("核对时间边界与模型版本"):
            display_table(folds, ["fold", "train_label_max", "valid_start", "valid_label_max", "eval_start", "train_rows", "valid_rows", "eval_rows", "model_version", "best_iteration"])
        value_col = next((column for column in ("strategy_total_return_net", "total_return_net", "excess_total_return") if column in folds), None)
        label_col = next((column for column in ("fold_id", "fold", "test_start", "start_date") if column in folds), None)
        if value_col and label_col:
            fig = go.Figure(go.Bar(x=folds[label_col].astype(str), y=folds[value_col], name=LABELS.get(value_col, value_col), marker_color=ACCENT))
            chart_layout(fig, "各评估区间收益", 300)
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
    with st.expander("研究筛选依据"):
        selected_detail = experiment_detail(experiments, selected_fold) if selected_fold else {}
        st.json(selected_detail.get("gate", gate) or {"状态": "等待研究结果"}, expanded=True)
        st.caption("筛选门槛应在查看实验结果前冻结。达到实验预算后仍未通过时，保留失败报告并显示等待。")

elif page == "信号检验":
    signals = read_frame(RESEARCH_DIR / "signal_metrics.csv")
    predictions = read_frame(RESEARCH_DIR / "predictions.csv")
    quantiles = read_frame(RESEARCH_DIR / "quantile_returns.csv")
    if signals.empty and predictions.empty:
        st.info("还没有信号检验结果。完成滚动评估后，这里显示模型排名与未来收益之间的关系。")
    if not signals.empty:
        signals = horizon_filter(signals, "signal_metric_horizon")
        if "experiment_id" in signals:
            experiments = signals["experiment_id"].dropna().astype(str).unique().tolist()
            preferred = summary.get("selected_experiment")
            selected_signal = st.selectbox("信号实验", experiments, index=experiments.index(preferred) if preferred in experiments else 0, key="signal_experiment") if experiments else None
            signals = experiment_filter(signals, selected_signal)
            experiment_rows = read_frame(RESEARCH_DIR / "experiments.csv")
            predictions = experiment_frame(experiment_rows, selected_signal, "predictions.csv", predictions)
            quantiles = experiment_frame(experiment_rows, selected_signal, "quantile_returns.csv", quantiles)
        st.subheader("排序能力与分组表现")
        st.caption("排名相关性比较预测排序与未来收益排序；数值接近零意味着该区间排序能力弱。")
        display_table(signals.tail(100))
        ic_column = next((column for column in ("rank_ic", "mean_rank_ic", "ic") if column in signals), None)
        if ic_column and "date" in signals:
            fig = go.Figure(go.Scatter(x=signals["date"], y=signals[ic_column], name="排名相关性", line={"color": ACCENT}))
            fig.add_hline(y=0, line_color=NEUTRAL, line_dash="dot")
            chart_layout(fig, "历史信号的排名相关性", 300)
            st.plotly_chart(fig, width="stretch")
    if not quantiles.empty and {"quantile", "mean_return"}.issubset(quantiles.columns):
        fig = go.Figure(go.Bar(x=quantiles["quantile"].astype(str), y=quantiles["mean_return"], marker_color=ACCENT, name="分组平均未来收益"))
        chart_layout(fig, "高分组是否对应更高未来收益", 300)
        fig.update_xaxes(title_text="分数组（5 为最高分组）")
        fig.update_yaxes(title_text="持有期平均收益（事后）", tickformat=".1%")
        st.plotly_chart(fig, width="stretch")
        display_table(quantiles)
    if not predictions.empty and "date" in predictions and "score" in predictions:
        predictions = horizon_filter(predictions, "prediction_horizon")
        dates = sorted(predictions["date"].dropna().unique())
        if dates:
            chosen = st.selectbox("历史信号日期", dates, index=len(dates) - 1, format_func=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
            day = predictions.loc[predictions["date"] == chosen].copy()
            ret_col = next((column for column in ("forward_return", "next_return", "target") if column in day), None)
            if ret_col:
                fig = go.Figure(go.Scatter(x=day["score"], y=day[ret_col], mode="markers", text=day.get("symbol"), marker={"color": ACCENT, "size": 8}, hovertemplate="股票 %{text}<br>分数 %{x:.5f}<br>未来收益 %{y:.2%}<extra></extra>"))
                chart_layout(fig, "历史预测分数与持有期收益（事后）", 340)
                fig.update_xaxes(title_text="相对强弱分数")
                fig.update_yaxes(title_text="未来收益（事后）", tickformat=".0%")
                st.plotly_chart(fig, width="stretch")
            display_table(day.sort_values("score", ascending=False).head(50))

elif page == "行情与数据":
    st.subheader("数据质量与覆盖")
    manifest = read_json(ROOT / "data" / "manifest.json")
    universe = read_json(ROOT / "data" / "universe.json")
    data_quality = quality or summary.get("data_quality", {}) or manifest.get("quality", {})
    issues = data_quality.get("issues", data_quality.get("limitations", [])) if isinstance(data_quality, dict) else []
    issues = message_list(issues)
    for issue in issues[:8]:
        st.warning(readable_message(issue))
    limitations = message_list(data_quality.get("limitations", universe.get("limitations", []))) if isinstance(data_quality, dict) else []
    if limitations:
        st.write("研究适用范围与数据限制：")
        for limitation in dict.fromkeys(readable_message(item) for item in limitations):
            st.write("• " + limitation)
    if universe:
        st.write(f"股票池依据：{universe.get('selection_method', universe.get('method', '详见股票池清单'))}")
        st.caption(f"历史选择时点：{universe.get('as_of', '未记录')}；本地日线文件：{len(raw_files)} 只。")
    else:
        st.warning("尚未建立可追溯的历史股票池清单，当前本地股票不能视为无偏历史股票池。")
    with st.expander("查看质量报告、来源与数据版本"):
        st.json(data_quality or manifest or {"状态": "尚未生成质量清单"})
        if universe:
            st.json(universe, expanded=False)
    if not raw_files:
        st.info("没有本地日线文件。先运行数据下载命令，再生成研究结果。")
        st.code(".\\.venv\\Scripts\\python.exe -m quant_stock fetch", language="powershell")
    else:
        symbols = [path.stem.replace("_daily", "") for path in raw_files]
        selected_symbol = st.selectbox("行情股票", symbols)
        price = read_frame(RAW_DIR / f"{selected_symbol}_daily.parquet")
        if not price.empty and "date" in price and "close" in price:
            price = price.sort_values("date")
            actual_col = "raw_close" if "raw_close" in price else None
            last = price.iloc[-1]
            st.write(f"本地最新日：**{last['date']:%Y-%m-%d}** · 实际收盘价：**{number(last[actual_col]) if actual_col else '未提供'}** · 复权收盘价：**{number(last['close'])}**")
            price = date_filter(price, "market_dates")
            if not price.empty:
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_trace(go.Scatter(x=price["date"], y=price["close"], name="收盘价（复权）", line={"color": ACCENT}), secondary_y=False)
                if "volume" in price:
                    fig.add_trace(go.Bar(x=price["date"], y=price["volume"], name="成交量", marker_color="rgba(144,164,186,0.28)"), secondary_y=True)
                chart_layout(fig, f"{selected_symbol} 日线行情", 420)
                fig.update_yaxes(title_text="复权价（用于历史比较）", secondary_y=False)
                fig.update_yaxes(title_text="成交量", showgrid=False, secondary_y=True)
                st.plotly_chart(fig, width="stretch")
            with st.expander("本地文件覆盖"):
                rows = []
                for path in raw_files:
                    frame = read_frame(path)
                    if not frame.empty and "date" in frame:
                        rows.append({"symbol": path.stem.replace("_daily", ""), "start_date": frame["date"].min(), "end_date": frame["date"].max(), "rows": len(frame), "实际报价": "有" if "raw_close" in frame else "未提供"})
                display_table(pd.DataFrame(rows))

elif page == "前瞻记录":
    st.write("冻结模型后，先记录当时的候选和执行条件，再等待后续行情核对。历史回测不能替代前瞻记录。")
    forecasts = read_frame(PAPER_DIR / "forecasts.csv")
    records = sorted(PAPER_DIR.rglob("*.json"), key=lambda path: path.stat().st_mtime_ns, reverse=True) if PAPER_DIR.exists() else []
    if forecasts.empty and not records:
        st.info("尚未保存前瞻记录。生成最新候选后，运行记录命令，将本次预测和模型版本固定下来。")
        st.code(".\\.venv\\Scripts\\python.exe -m quant_stock paper-record", language="powershell")
    if not forecasts.empty:
        display_table(forecasts.tail(100))
        st.download_button("下载前瞻记录", forecasts.to_csv(index=False).encode("utf-8-sig"), "前瞻记录.csv", "text/csv")
    if records:
        selected_record = st.selectbox("记录快照", records, format_func=lambda path: path.name)
        snapshot = read_json(selected_record)
        st.json(snapshot, expanded=False)
        st.caption("记录应保留原始生成时间、数据日期、模型版本和当时的条件；新版本不能覆盖旧预测。")
    replay = read_frame(PAPER_DIR / "replay.csv")
    if not replay.empty:
        st.subheader("前瞻回放")
        display_table(replay.tail(100))
        st.caption("观察收益用于核对当时信号，并不表示已成交。事后补录的信号不计作前瞻样本。")
    elif not forecasts.empty:
        st.caption("行情更新后可运行回放，区分尚未到期、到期观察和事后记录。")
        st.code(".\\.venv\\Scripts\\python.exe -m quant_stock paper-replay", language="powershell")

    # The execution ledger measures a different thing from the replay above:
    # the replay asks "did the signal pay off", this asks "what did it cost to
    # act on it". It is a separate page section because neither answers the other.
    st.divider()
    st.subheader("执行成本台账")
    st.caption("记录策略本会下的单与信号次日开盘基准价，回填后统计开盘价相对当日成交均价的偏离。"
               "这不是真实滑点——真实滑点还需要券商回报，日线数据给不出。")
    entries = read_frame(EXECUTION_DIR / "orders.csv")
    fills = read_frame(EXECUTION_DIR / "fills.csv")
    if entries.empty:
        st.info("尚无模拟盘委托。运行 predict 生成候选后，按调仓节奏记录第一份委托。")
        st.code(".\\.venv\\Scripts\\python.exe -m quant_stock paper-orders", language="powershell")
    else:
        settled = int(fills["status"].eq("已回填").sum()) if "status" in fills else 0
        pending = len(fills) - settled if not fills.empty else len(entries)
        cols = st.columns(3)
        cols[0].metric("委托笔数", len(entries))
        cols[1].metric("已回填", settled)
        cols[2].metric("待回填", pending)
        display_table(entries.sort_values("signal_date", ascending=False).tail(100),
                      ["signal_date", "earliest_execution_date", "symbol", "action", "side",
                       "horizon", "rank", "reference_price", "status"])
        st.caption("调仓周期为 10 个交易日；同一信号日重跑会覆盖当日计划，其余日期只增不改。")
    if not fills.empty:
        filled = fills.loc[fills["status"].eq("已回填")] if "status" in fills else fills.iloc[0:0]
        if filled.empty:
            st.info("委托已记录，但执行日行情尚未回填。执行日收盘后运行 paper-settle。")
            st.code(".\\.venv\\Scripts\\python.exe -m quant_stock paper-settle", language="powershell")
        else:
            display_table(filled.tail(100),
                          ["symbol", "side", "entry_date", "reference_price", "vwap",
                           "open_vs_vwap_bps", "status"])
            report = read_json(EXECUTION_DIR / "slippage_report.json")
            if report:
                st.write(f"已观测样本 **{report.get('n', 0)}** 笔，均值 "
                         f"**{number(report.get('mean_bps'), 2)} bp**。")
                st.caption(str(report.get("interpretation", "")))
                if "样本不足" in str(report.get("status", "")):
                    st.warning(f"样本不足（{report.get('n', 0)} 笔）：目前只能记描述统计，"
                               "不能据此判断执行成本的分布。")

elif page == "全市场准备":
    st.write("从证券名录、实际行情到训练资格逐项核验。覆盖进度与一期研究结果分别保存。")
    coverage = read_json(MARKET_DIR / "coverage.json")
    inventory = read_json(ROOT / "reports" / "MARKET_INVENTORY.json")
    market_summary = read_json(MARKET_DIR / "training" / "summary.json")
    if not coverage:
        st.info("尚未生成全市场行情覆盖报告。已有证券名录不等于行情已经下载或模型已经训练。")
    else:
        st.write("数据准备状态：**" + phase2_status(coverage.get("status", "incomplete")) + "**")
        if coverage.get("as_of") or coverage.get("checked_at"):
            st.caption("覆盖检查时间：" + str(coverage.get("checked_at", coverage.get("as_of"))))
    if coverage.get("full_market_verified") is not True:
        st.warning("全 A 股覆盖尚未核验完成；缺失交易所、历史退市记录或行情字段须保留在报告中。")
    st.dataframe(market_coverage_table(coverage, inventory), hide_index=True, width="stretch")
    st.caption("名录含历史退市候选，数量不等于当前上市股票数。已有行情也不等于满足历史、报价与交易状态要求。")
    if coverage.get("inventory_count") is not None:
        st.caption("当前二期证券名录总记录：" + number(coverage.get("inventory_count"), 0))
    elif inventory:
        st.caption("名录来源状态：" + phase2_status(inventory.get("source_status"))
                   + "；名录候选总记录：" + number(inventory.get("candidate_a_share_securities"), 0))
    limitations = message_list(coverage.get("limitations"))
    st.write("全市场历史成员、代码迁移与终止结算仍需独立核验；当前名单不能直接回填过去并视为无偏股票池。")
    source_status = coverage.get("source_status", {})
    source_rows = record_list(source_status.get("sources", [])) if isinstance(source_status, dict) else []
    if source_rows:
        source_failures = any(item.get("status") == "failed" for item in source_rows)
        with st.expander("证券名录来源检查", expanded=source_failures):
            source_table = pd.DataFrame(source_rows)
            if "status" in source_table:
                source_table["status"] = source_table.status.map(phase2_status)
            display_table(source_table, ["source", "exchange", "status", "rows", "added", "error"])
            if source_failures:
                st.warning("部分证券名录来源读取失败，已有名录会保留；该交易所的名单更新尚未完成。")
    failures = coverage.get("failures", [])
    if failures:
        with st.expander("下载失败与待补数据", expanded=True):
            failure_rows = [item if isinstance(item, dict) else {"内容": str(item)} for item in failures] if isinstance(failures, list) else [{"内容": event_text(failures)}]
            display_table(pd.DataFrame(failure_rows).head(100))
            st.caption("失败记录会保留；此处最多显示最近报告中的 100 条。")
    securities = pd.DataFrame(record_list(coverage.get("securities", [])))
    if not securities.empty:
        with st.expander("查看已核验证券与字段"):
            if "exchange" in securities:
                available_markets = sorted(securities.exchange.dropna().astype(str).unique())
                market = st.selectbox("查看交易所", ["全部"] + available_markets, key="market_coverage_exchange")
                if market != "全部":
                    securities = securities.loc[securities.exchange.astype(str).eq(market)]
            display_table(securities.head(100), ["security_id", "exchange", "symbol", "name", "rows", "start_date", "end_date", "execution_fields_complete", "source", "status", "error"])
            st.caption("列表最多显示 100 条，完整字段以本地覆盖报告为准。")
    with st.expander("更新数据的命令与完整报告"):
        st.write("先检查命令帮助和计划，再按批次下载；页面刷新只读取文件。")
        st.code(".\\.venv\\Scripts\\python.exe scripts\\market_data.py status\n.\\.venv\\Scripts\\python.exe scripts\\market_data.py fetch --dry-run --max-symbols 20", language="powershell")
        st.json(coverage or inventory or {"状态": "尚无覆盖记录"}, expanded=False)
        for limitation in limitations:
            st.caption(readable_message(limitation))

    st.subheader("全市场研究训练")
    training_status = read_json(MARKET_DIR / "training" / "status.json")
    if training_status.get("status") in ("running", "training"):
        st.info("当前训练任务正在运行，下面显示最近已完成的产物；本页不会启动重复训练。")
    if not market_summary:
        st.info("尚无全市场训练结果。先完成数据覆盖与训练资格检查，再运行训练命令。")
    else:
        st.write("训练运行状态：**" + phase2_status(market_summary.get("status", "unknown")) + "**")
        market_gate, _, market_gate_label = gate_view(market_summary.get("research_gate", {}))
        st.warning("研究验证状态：" + market_gate_label + "。以下分数仅供研究观察，不能作为已满足买入条件的信号。")
        for reason in message_list(market_gate.get("reasons")):
            st.write("• " + readable_message(reason))
        train_coverage = market_summary.get("coverage", {})
        if isinstance(train_coverage, dict) and train_coverage:
            st.caption("本次研究数据：名录记录 " + number(train_coverage.get("inventory_count"), 0)
                       + "；已有行情 " + number(train_coverage.get("available_count"), 0)
                       + "；特征可用证券 " + number(train_coverage.get("feature_ready_securities"), 0)
                       + "。实际进入拟合的证券数以各周期窗口为准。")
        horizon_rows = []
        horizons = market_summary.get("horizons", {})
        for horizon, result in (horizons.items() if isinstance(horizons, dict) else []):
            result = result if isinstance(result, dict) else {}
            fitted = result.get("fitted_scope", {})
            fitted = fitted if isinstance(fitted, dict) else {}
            horizon_rows.append({"周期（交易日）": str(horizon), "实际训练证券": number(fitted.get("train_securities"), 0),
                                 "实际验证证券": number(fitted.get("valid_securities"), 0),
                                 "训练样本行": number(fitted.get("train_rows"), 0), "验证样本行": number(fitted.get("valid_rows"), 0),
                                 "历史滚动段": event_text(result.get("folds")), "平均 Rank IC": number(result.get("rank_ic"), 4),
                                 "模型版本": event_text(result.get("model_version"))})
        if horizon_rows:
            st.dataframe(pd.DataFrame(horizon_rows), hide_index=True, width="stretch")
        st.caption("本页只报告信号研究。组合成本、可成交性与 AI 事件的收益增量仍需另外验证。")
        market_predictions = read_frame(MARKET_DIR / "training" / "latest_predictions.csv")
        if market_predictions.empty:
            st.info("尚无可展示的研究排序。模型拟合完成也可能因特征或数据不足而没有结果。")
        else:
            market_predictions = horizon_filter(market_predictions, "market_training_horizon")
            # Phase two ranks are observations even if an upstream file contains
            # an accidental trading state. They never rewrite phase-one signals.
            market_predictions["status"] = "研究观察"
            if "rank" in market_predictions:
                market_predictions = market_predictions.sort_values("rank")
            display_table(market_predictions.head(30), ["rank", "security_id", "exchange", "symbol", "name", "horizon", "score", "status", "signal_date", "model_version"])
            st.caption("显示当前周期前 30 条；相对强弱分数不是上涨概率，AI 事件也尚未构成经验证的收益增量。")
        with st.expander("训练版本与适用限制"):
            st.json(market_summary, expanded=False)

elif page == "AI事件":
    st.write("查看政策、公告与新闻的原文事实、AI 影响假设和可用时点。每次分析保留来源与版本。")
    event_status = read_json(EVENTS_DIR / "status.json")
    events = read_frame(EVENTS_DIR / "events.csv")
    st.caption("AI 分析使用本机 Codex 的订阅登录路径，受账号额度限制。页面刷新只读取结果，不触发分析调用。")
    if event_status:
        counts = [{"资料总数": event_status.get("total_documents", "未记录"),
                   "待分析": event_status.get("pending", "未记录"),
                   "已分析": event_status.get("analyzed", "未记录"),
                   "分析失败或待恢复": event_status.get("failed", "未记录"),
                   "原文采集失败": event_status.get("fetch_failures", "未记录")}]
        st.dataframe(pd.DataFrame(counts), hide_index=True, width="stretch")
        state = event_status.get("status")
        if state:
            st.write("事件处理状态：**" + phase2_status(state) + "**")
        auth = event_status.get("auth_status", event_status.get("subscription_auth_status", event_status.get("authentication")))
        if auth:
            st.caption("订阅认证状态：" + (phase2_status(auth) if isinstance(auth, str) else event_text(auth)))
        if event_status.get("last_run"):
            last_run = event_status["last_run"]
            if isinstance(last_run, dict):
                st.caption("最近分析：" + event_text(last_run.get("completed_at", last_run.get("started_at")))
                           + " · " + phase2_status(last_run.get("status")))
            else:
                st.caption("最近分析：" + event_text(last_run))
        for limitation in message_list(event_status.get("limitations")):
            st.caption(readable_message(limitation))
    else:
        st.info("尚未生成事件分析记录。先采集可追溯原文，再通过 Codex 分析并保存结果。")
    st.warning("AI 判断是影响假设，可能不完整或有误。历史文章的今日解读不能当作无未来知识的历史预测。")
    if not events.empty:
        displayed = events.copy()
        if "analysis_status" in displayed:
            states = sorted(displayed.analysis_status.dropna().astype(str).unique())
            selected_state = st.selectbox("分析状态", ["全部"] + states, format_func=lambda value: "全部" if value == "全部" else phase2_status(value), key="events_status_filter")
            if selected_state != "全部":
                displayed = displayed.loc[displayed.analysis_status.astype(str).eq(selected_state)]
            displayed["analysis_status"] = displayed.analysis_status.map(phase2_status)
        display_table(displayed.tail(100), ["event_id", "title", "analysis_status", "event_type", "published_at", "available_at", "source_url", "model_id"])
        if "event_id" in displayed and not displayed.empty:
            ids = displayed.event_id.dropna().astype(str).unique().tolist()
            titles = displayed.set_index(displayed.event_id.astype(str)).get("title", pd.Series(dtype=str)).to_dict()
            selected_event = st.selectbox("事件详情", ids, format_func=lambda value: str(titles.get(value, value)), key="events_detail")
            row = displayed.loc[displayed.event_id.astype(str).eq(selected_event)].iloc[-1].to_dict()
            detail = safe_event_detail(selected_event)
            document = detail.get("document", {}) if isinstance(detail.get("document"), dict) else {}
            analysis = detail.get("analysis", {}) if isinstance(detail.get("analysis"), dict) else {}
            analysis_metadata = detail.get("analysis_metadata", {}) if isinstance(detail.get("analysis_metadata"), dict) else {}
            merged = {**row, **document, **detail, **analysis, **analysis_metadata}
            st.subheader(str(merged.get("title", "事件详情")))
            url = str(merged.get("source_url", ""))
            if url.startswith(("https://", "http://")):
                st.link_button("查看原文", url)
            if "evidence_spans" not in merged:
                evidence = []
                for fact in record_list(analysis.get("facts", [])):
                    evidence.append({"事实": fact.get("claim"), "原文证据": fact.get("evidence")})
                for security in record_list(analysis.get("securities", [])):
                    evidence.append({"关联证券": security.get("code"), "交易所": security.get("exchange"),
                                     "关联依据": security.get("association"), "原文证据": security.get("evidence")})
                for industry in record_list(analysis.get("industries", [])):
                    evidence.append({"相关行业": industry.get("industry"), "关联假设": industry.get("hypothesis"),
                                     "原文证据": industry.get("evidence")})
                merged["evidence_spans"] = evidence or None
            for label, keys in (("原文事实", ("facts_summary", "facts")),
                                ("AI 影响假设", ("impact_hypothesis", "direction_hypothesis")),
                                ("证据与相关证券依据", ("evidence_spans", "exposure_evidence", "evidence")),
                                ("不确定性", ("uncertainty", "missing_fields"))):
                value = next((merged.get(key) for key in keys if merged.get(key) is not None and event_text(merged.get(key)) not in ("", "nan", "未记录")), None)
                st.write("**" + label + "**")
                st.text(event_text(value))
                if label == "原文事实":
                    st.caption("事实摘录由 AI 提取，请核对原文；来源中的意见、建议和预测仍保留其原有性质。")
            timing = {LABELS.get(key, {"first_seen_at": "首次取得时间", "timestamp_precision": "时间精度", "prompt_version": "提示词版本", "model_version": "模型版本"}.get(key, key)): event_text(merged.get(key))
                      for key in ("published_at", "first_seen_at", "available_at", "analyzed_at", "timestamp_precision", "model_id", "model_version", "prompt_version")}
            timing["时间精度"] = {"unknown": "未知", "date": "仅日期", "datetime": "日期与时间", "second": "精确到秒"}.get(timing["时间精度"], timing["时间精度"])
            st.dataframe(pd.DataFrame([timing]), hide_index=True, width="stretch")
            st.caption("最早可用时间包含实际取得与分析完成时点；今天分析的旧文章不会回填成过去当时的预测。")
            with st.expander("完整事件记录"):
                st.json(detail or row, expanded=False)
            attempt = detail.get("last_attempt", {})
            if isinstance(attempt, dict) and attempt.get("error"):
                st.warning("最近一次分析未完成：" + str(attempt["error"]))
    else:
        st.caption("没有可展示的事件；不会用示例新闻填充正式分析列表。")
    with st.expander("事件分析命令与运行记录"):
        st.write("采集原文后执行分析，原文导入和模型调用分别进行。额度不足或失败时保留待处理记录。")
        st.code(".\\.venv\\Scripts\\python.exe scripts\\events.py status\n.\\.venv\\Scripts\\python.exe scripts\\events.py analyze --limit 3", language="powershell")
        st.json(event_status or {"状态": "尚未运行"}, expanded=False)
    st.caption("事件分析与一期研究候选分别保存；不会改写过去的收盘预测，也不会自动发送订单。")
