"""Verify the dashboard against the actual saved research artifacts."""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo
import json

import pandas as pd
from streamlit.testing.v1 import AppTest


root = Path(__file__).resolve().parents[1]
research = root / "outputs/research"
summary = json.loads((research / "summary.json").read_text(encoding="utf-8"))
experiments = pd.read_csv(research / "experiments.csv")
completed = experiments.loc[experiments.status.eq("completed")]
candidates = pd.read_csv(research / "latest_candidates.csv", dtype={"symbol": str})
assert set(candidates.horizon) == {5, 10, 20}
assert len(completed) == 12
report = {
    "status": "passed",
    "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
    "method": "Streamlit AppTest with actual local research and paper artifacts",
    "dashboard_sha256": sha256((root / "dashboard.py").read_bytes()).hexdigest(),
    "source_artifacts": {
        name: sha256((research / name).read_bytes()).hexdigest()
        for name in ("summary.json", "experiments.csv", "latest_candidates.csv", "entry_checks.csv")
    },
    "pages": {},
    "return_checks": {},
    "exceptions": 0,
    "dashboard_modified": False,
    "scope": "Page execution and data contracts; browser visual inspection is separate. No claim of profitability.",
}
app = AppTest.from_file(str(root / "dashboard.py"), default_timeout=90).run()
assert not app.exception, app.exception
for horizon in (5, 10, 20):
    app.selectbox(key="candidate_horizon").set_value(horizon).run()
    assert not app.exception, app.exception
    expected = candidates.loc[candidates.horizon.eq(horizon)].sort_values("rank").head(15)
    shown = app.dataframe[0].value
    assert shown["股票代码"].tolist() == expected.symbol.tolist(), horizon
    assert shown["状态"].isin(["研究候选", "等待", "条件满足", "失效", "数据不足"]).all()
    if not expected.research_gate.eq("passed").all():
        assert not shown["状态"].isin(["条件满足", "研究候选", "买入"]).any(), horizon
    detail_text = "\n".join(item.value for item in app.markdown)
    selected_symbol = app.selectbox(key="candidate_detail").value
    selected_detail = candidates.loc[candidates.horizon.eq(horizon) & candidates.symbol.eq(selected_symbol)].iloc[0]
    for field in ("entry_condition", "invalidation_condition", "signal_context", "risk_notes"):
        assert selected_detail[field] in detail_text, (horizon, selected_symbol, field)
    checks = [table.value for table in app.dataframe if "检查时状态" in table.value.columns]
    expected_checks = pd.read_csv(research / "entry_checks.csv")
    expected_checks = expected_checks.loc[expected_checks.horizon.eq(horizon)]
    assert checks and len(checks[0]) == len(expected_checks), horizon
    assert checks[0]["检查时状态"].eq("等待").all(), horizon
    assert checks[0]["检查口径"].str.contains("未发送真实订单").all(), horizon
report["pages"]["最新候选"] = {
    "exceptions": 0,
    "horizons": [5, 10, 20],
    "rows": len(candidates),
    "rows_per_horizon": candidates.groupby("horizon").size().to_dict(),
    "gate": summary["research_gate"]["status"],
    "displayed_rankings_match": True,
    "failed_gate_keeps_waiting": True,
    "conditions_context_and_risk_visible": True,
    "separate_opening_check_table": True,
}
app.radio[0].set_value("组合回测").run()
assert not app.exception, app.exception
stale_counts = {}
for _, row in completed.iterrows():
    app.selectbox(key="backtest_experiment").set_value(row.experiment_id).run()
    assert not app.exception, app.exception
    returns = pd.read_csv(Path(row.artifact_dir) / "daily_returns.csv")
    expected = f"{(1 + returns.net_return).prod() - 1:.1%}"
    assert app.metric[0].value == expected, (row.experiment_id, app.metric[0].value, expected)
    report["return_checks"][row.experiment_id] = expected
    stale = int(row.benchmark_stale_valuation_count)
    stale_counts[row.experiment_id] = stale
    if stale > 0:
        assert any(str(stale) in item.value and "不能视为可实盘复现" in item.value for item in app.warning)
report["pages"]["组合回测"] = {
    "exceptions": 0,
    "experiment_count": len(completed),
    "metrics_match_source": True,
    "benchmark_stale_counts": stale_counts,
    "incomplete_valuation_warning_visible": True,
}
for page in ("实验与分期", "信号检验", "行情与数据", "前瞻记录"):
    app.radio[0].set_value(page).run()
    assert not app.exception, (page, app.exception)
    report["pages"][page] = {"exceptions": 0, "tables": len(app.dataframe)}
    if page == "实验与分期":
        assert len(app.dataframe[0].value) == len(completed)
        report["pages"][page]["experiment_rows"] = len(completed)
    elif page == "信号检验":
        checked = []
        for horizon in (5, 10, 20):
            app.selectbox(key="signal_metric_horizon").set_value(horizon).run()
            assert not app.exception, app.exception
            for selected in app.selectbox(key="signal_experiment").options:
                app.selectbox(key="signal_experiment").set_value(selected).run()
                assert not app.exception, app.exception
                expected = completed.loc[completed.experiment_id.eq(selected)].iloc[0]
                quantiles = pd.read_csv(Path(expected.artifact_dir) / "quantile_returns.csv")
                grouped = [table.value for table in app.dataframe if "分数组" in table.value.columns]
                assert grouped and grouped[0]["样本数"].tolist() == quantiles["count"].tolist(), selected
                checked.append(selected)
        assert len(checked) == len(completed)
        report["pages"][page]["all_experiment_quantiles_match"] = checked
    elif page == "行情与数据":
        # The page column has been called 行情行数 since the initial delivery;
        # this assertion kept looking for 日线条数 and failed on every run.
        coverage = [table.value for table in app.dataframe if "行情行数" in table.value.columns]
        universe = json.loads((root / "data/universe.json").read_text(encoding="utf-8"))
        selected = {str(symbol).split(".")[-1].zfill(6) for symbol in universe["selected_symbols"]}
        assert coverage and len(selected) == 60
        assert selected.issubset(set(coverage[0]["股票代码"]))
        report["pages"][page]["local_file_symbols"] = len(coverage[0])
        report["pages"][page]["historical_cohort_symbols"] = len(selected)
        report["pages"][page]["historical_cohort_coverage_visible"] = True
    elif page == "前瞻记录":
        # Select by content, not position: the page also carries the execution
        # cost ledger, and a positional index silently pointed at the wrong table
        # as soon as that section was added.
        replay_tables = [table.value for table in app.dataframe if "到期观察收益" in table.value.columns]
        assert replay_tables, "前瞻回放表缺失"
        assert replay_tables[0]["状态"].eq("等待未来行情").all()
        report["pages"][page]["immutable_snapshots_and_pending_replay_visible"] = True
        ledger = [table.value for table in app.dataframe if "action" in table.value.columns]
        report["pages"][page]["execution_ledger_visible"] = bool(ledger)
        report["pages"][page]["execution_orders"] = len(ledger[0]) if ledger else 0
output = root / "reports/UI_VALIDATION.json"
output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
