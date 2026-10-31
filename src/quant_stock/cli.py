from __future__ import annotations

import argparse
import json
from pathlib import Path
import tomllib

from .data import DEFAULT_RAW_DIR, PROJECT_ROOT, download_many
from .paper import record_orders, settle_orders, summarise
from .research import (
    OUTPUT, check_entries, data_quality, experiment_plan, generate_latest, get_universe, now,
    record_forecast, replay_forecasts, research_panel, run_research, write_json,
)

CONFIG_PATH = PROJECT_ROOT / 'config.toml'


def _load_config(path: Path = CONFIG_PATH) -> dict:
    with Path(path).open('rb') as stream:
        return tomllib.load(stream)


def _normalize_date(value: str) -> str:
    if value.lower() == 'today':
        return now().strftime('%Y%m%d')
    import pandas as pd
    return pd.Timestamp(value).strftime('%Y%m%d')


def _symbols_from_arg(value: str | None, config: dict) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()] if value else get_universe(config)[0]


def command_fetch(args: argparse.Namespace) -> None:
    config = _load_config(args.config)
    paths, failures = download_many(
        symbols=_symbols_from_arg(args.symbols, config),
        start_date=_normalize_date(args.start_date or str(config.get('start_date', '20150101'))),
        end_date=_normalize_date(args.end_date or str(config.get('end_date', 'today'))),
        adjust=args.adjust if args.adjust is not None else str(config.get('adjust', 'qfq')),
        provider=args.provider or str(config.get('provider', 'baostock')), output_dir=DEFAULT_RAW_DIR,
    )
    print(f'已保存 {len(paths)} 只证券；失败 {len(failures)} 只。清单：data/manifest.json')


def command_cohort(args: argparse.Namespace) -> None:
    from .universe import fetch_historical_cohort, fetch_trade_calendar
    result = fetch_historical_cohort(args.as_of, args.limit, args.end_date)
    print(json.dumps({'selected': len(result['selected_symbols']), 'failed': result.get('failed_symbols', [])}, ensure_ascii=False))
    print(json.dumps(fetch_trade_calendar(start_date=args.as_of, end_date=args.calendar_end), ensure_ascii=False))


def command_research(args: argparse.Namespace) -> None:
    config = _load_config(args.config)
    if args.evaluation_start:
        config.setdefault('research', {})['evaluation_start'] = args.evaluation_start
    summary = run_research(config, only=args.only.split(',') if args.only else None)
    print(json.dumps({'completed': summary['completed_experiments'], 'failed': summary['failed_experiments'],
                      'selected': summary['selected_experiment'], 'gate': summary['research_gate']}, ensure_ascii=False, indent=2))


def command_backtest(args: argparse.Namespace) -> None:
    config = _load_config(args.config)
    if args.train_end:
        import pandas as pd
        config.setdefault('research', {})['evaluation_start'] = str((pd.Timestamp(args.train_end) + pd.Timedelta(days=1)).date())
    if args.cost_bps is not None:
        config['cost_bps'] = args.cost_bps
    if args.top_fraction is not None:
        symbols, _ = get_universe(config)
        config.setdefault('research', {})['top_k'] = max(1, int(len(symbols) * args.top_fraction))
    run_research(config, only=[f'lightgbm15_h{args.horizon}'])


def _coverage_gaps(panel, config: dict) -> list[str]:
    """Symbols that traded on the newest session but have no bar for it.

    ``data_quality`` checks that every row present on the latest date is complete,
    which is a different question from whether every security is present at all.
    An interrupted download satisfies it: 31 of 60 names carry the new session,
    the other 29 are simply absent, and the panel looks complete because nothing
    it contains is null. Scoring a cross-sectional model on a 31-name universe
    while reporting a 60-name one would silently change the strategy.

    A name that genuinely did not trade (suspension) is still absent, so this
    reports the gap rather than refusing outright; the caller decides.
    """
    import pandas as pd
    from .research import get_universe
    symbols, _ = get_universe(config)
    latest = pd.Timestamp(panel["date"].max())
    present = set(panel.loc[panel["date"] == latest, "symbol"].astype(str).str.zfill(6))
    previous = sorted(pd.Timestamp(d) for d in panel["date"].unique() if pd.Timestamp(d) < latest)
    if not previous:
        return []
    prior = set(panel.loc[panel["date"] == previous[-1], "symbol"].astype(str).str.zfill(6))
    expected = {str(s).zfill(6) for s in symbols} & prior
    return sorted(expected - present)


def command_predict(args: argparse.Namespace) -> None:
    config = _load_config(args.config)
    panel, _ = research_panel(config)
    gaps = _coverage_gaps(panel, config)
    if gaps:
        raise SystemExit(
            f"最新交易日的行情不完整：{len(gaps)} 只上一交易日有行情的证券缺少当日数据"
            f"（{', '.join(gaps[:8])}{'…' if len(gaps) > 8 else ''}）。"
            "现在生成预测会让横截面排序建立在缩小的股票池上。请先补齐行情。")
    candidates = generate_latest(config)
    print(candidates[['symbol', 'horizon', 'rank', 'status', 'signal_date', 'earliest_execution_date']].head(15).to_string(index=False))
    print(f'已保存 {len(candidates)} 条研究预测至 {OUTPUT / "latest_candidates.csv"}')


def command_doctor(args: argparse.Namespace) -> None:
    panel, universe = research_panel(_load_config(args.config))
    result = data_quality(panel, universe)
    write_json(OUTPUT / 'quality.json', result)
    print(json.dumps({k: value for k, value in result.items() if k not in {'coverage', 'universe'}}, ensure_ascii=False, indent=2, default=str))


def command_paper_record(args: argparse.Namespace) -> None:
    print(f'预测快照：{record_forecast()}')


def command_paper_replay(args: argparse.Namespace) -> None:
    result = replay_forecasts(_load_config(args.config))
    print(result['status'].value_counts().to_string())
    print('回放结果：outputs/paper/replay.csv')


def command_check_entry(args: argparse.Namespace) -> None:
    result = check_entries(_load_config(args.config))
    print(result['entry_status'].value_counts().to_string())
    print('模拟条件检查：outputs/research/entry_checks.csv；原预测保持不变。')


def command_paper_orders(args: argparse.Namespace) -> None:
    result = record_orders(_load_config(args.config))
    print(f'模拟盘委托：{len(result)} 条，已写入 outputs/paper/execution/orders.csv（未发送任何订单）')


def command_paper_settle(args: argparse.Namespace) -> None:
    result = settle_orders(_load_config(args.config))
    counts = result['status'].value_counts().to_string()
    print(counts)
    print('回填结果：outputs/paper/execution/fills.csv')


def command_paper_slippage(args: argparse.Namespace) -> None:
    print(json.dumps(summarise(), ensure_ascii=False, indent=2, default=str))


def command_etf_fetch(args: argparse.Namespace) -> None:
    from .etf import KNOWN_FUNDS, download
    symbols = ([item.strip() for item in args.symbols.split(',') if item.strip()]
               if args.symbols else list(KNOWN_FUNDS))
    reports, failures = [], []
    for symbol in symbols:
        try:
            reports.append(download(symbol, start_date=args.start_date, end_date=args.end_date))
            report = reports[-1]
            print(f"{symbol} {report['name']}: {report['rows']} 行 "
                  f"{report['start']}→{report['end']}，折算 {len(report['corporate_actions'])} 处，"
                  f"残留断裂 {report['remaining_breaks']}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one fund must not sink the batch
            failures.append((symbol, str(exc)))
            print(f"{symbol} 失败：{exc}", flush=True)
    print(json.dumps({"saved": len(reports), "failed": len(failures),
                      "failures": failures[:5]}, ensure_ascii=False))


def command_etf_show(args: argparse.Namespace) -> None:
    from .etf import summary
    print(json.dumps(summary(args.symbol), ensure_ascii=False, indent=2))


def command_etf_research(args: argparse.Namespace) -> None:
    from .etf_research import run
    symbols = ([item.strip() for item in args.symbols.split(',') if item.strip()]
               if args.symbols else ["513770"])
    for symbol in symbols:
        summary = run(symbol)
        best = summary["metrics"]
        print(json.dumps({
            "symbol": summary["symbol"], "selected": summary["selected_experiment"],
            "gate": summary["gate"]["status"], "reasons": summary["gate"]["reasons"],
            "excess": best.get("excess_total_return"),
            "sharpe": best.get("strategy_sharpe_no_risk_free"),
            "compounded_excess_quarterly": best.get("compounded_excess"),
        }, ensure_ascii=False, indent=2))


def command_etf_signal(args: argparse.Namespace) -> None:
    from .etf_research import latest_signal
    print(json.dumps(latest_signal(args.symbol), ensure_ascii=False, indent=2))


def command_daily(args: argparse.Namespace) -> None:
    if args.fetch:
        command_fetch(argparse.Namespace(config=args.config, symbols=None, start_date=None, end_date=None, adjust=None, provider=None))
    command_predict(args)
    command_paper_record(args)
    command_check_entry(args)
    command_paper_replay(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='quant-stock', description='A股量化研究与候选分析工作台')
    parser.add_argument('--config', type=Path, default=CONFIG_PATH, help='配置文件路径')
    commands = parser.add_subparsers(dest='command', required=True)
    fetch = commands.add_parser('fetch', help='更新当前研究股票池行情并保存版本')
    fetch.add_argument('--symbols')
    fetch.add_argument('--start-date')
    fetch.add_argument('--end-date')
    fetch.add_argument('--adjust', choices=('', 'qfq', 'hfq'))
    fetch.add_argument('--provider', choices=('baostock', 'akshare'))
    fetch.set_defaults(handler=command_fetch)
    cohort = commands.add_parser('fetch-cohort', help='从历史日期成分建立固定队列并下载行情')
    cohort.add_argument('--as-of', default='2015-01-05')
    cohort.add_argument('--limit', type=int, default=60)
    cohort.add_argument('--end-date', default='today')
    cohort.add_argument('--calendar-end', default='2027-01-31')
    cohort.set_defaults(handler=command_cohort)
    research = commands.add_parser('research', help='执行预设滚动实验，最多24组，保存模型和最新研究候选')
    research.add_argument('--only', help='仅执行计划中指定实验，逗号分隔；完整实验仍计入预算')
    research.add_argument('--evaluation-start')
    research.set_defaults(handler=command_research)
    backtest = commands.add_parser('backtest', help='兼容入口：修正时序的LightGBM滚动回测')
    backtest.add_argument('--train-end')
    backtest.add_argument('--top-fraction', type=float)
    backtest.add_argument('--cost-bps', type=float)
    backtest.add_argument('--horizon', type=int, choices=(5, 10, 20), default=5)
    backtest.set_defaults(handler=command_backtest)
    for name, help_text, handler in (
        ('predict', '重新拟合近期成熟标签并生成最新候选', command_predict),
        ('doctor', '检查研究股票池、成交数据和交易日历', command_doctor),
        ('paper-record', '保存不可覆盖的前瞻预测快照', command_paper_record),
        ('paper-replay', '用后续行情回放前瞻观察记录', command_paper_replay),
        ('check-entry', '用已知开盘报价检查模拟买入条件，不发送订单', command_check_entry),
        ('paper-orders', '记录模拟盘委托清单与基准价，不发送订单', command_paper_orders),
        ('paper-settle', '回填执行日的基准价与VWAP偏离', command_paper_settle),
        ('paper-slippage', '汇总已观测的执行成本分布', command_paper_slippage),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
    etf_fetch = commands.add_parser('etf-fetch', help='下载并修复 ETF 日线（独立轨道，不进入股票横截面）')
    etf_fetch.add_argument('--symbols', help='逗号分隔的基金代码；默认全部已知基金')
    etf_fetch.add_argument('--start-date', default='20200101')
    etf_fetch.add_argument('--end-date', default='today')
    etf_fetch.set_defaults(handler=command_etf_fetch)
    etf_show = commands.add_parser('etf-show', help='查看单只 ETF 的描述性统计，不含任何预测')
    etf_show.add_argument('symbol')
    etf_show.set_defaults(handler=command_etf_show)
    etf_research = commands.add_parser('etf-research', help='单标的时序研究（独立预算，不与股票横截面共用）')
    etf_research.add_argument('--symbols', help='逗号分隔；默认 513770')
    etf_research.set_defaults(handler=command_etf_research)
    etf_signal = commands.add_parser('etf-signal', help='用选中的 ETF 实验给最新交易日打分')
    etf_signal.add_argument('symbol', nargs='?', default='513770')
    etf_signal.set_defaults(handler=command_etf_signal)
    daily = commands.add_parser('daily', help='最新推理、前瞻记录及回放；--fetch先更新行情')
    daily.add_argument('--fetch', action='store_true')
    daily.set_defaults(handler=command_daily)
    plan = commands.add_parser('plan', help='查看预设实验，不启动训练')
    plan.set_defaults(handler=lambda args: print(json.dumps(experiment_plan(), ensure_ascii=False, indent=2)))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)
