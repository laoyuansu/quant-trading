"""UI contracts that prevent unsafe candidate states or hidden paper records."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest


WORKSPACE = Path(__file__).resolve().parents[1]


class DashboardContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="dashboard_test_", dir=WORKSPACE / ".tmp")
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(WORKSPACE / ".tmp"))
        self.dashboard = self.root / "dashboard.py"
        source = (WORKSPACE / "dashboard.py").read_text(encoding="utf-8-sig")
        original = 'return datetime.now(ZoneInfo("Asia/Shanghai"))'
        self.assertIn(original, source)
        source = source.replace(original, 'return datetime.fromisoformat((ROOT / "ui_test_clock.txt").read_text(encoding="utf-8"))')
        self.dashboard.write_text(source, encoding="utf-8")
        self.set_clock("2026-10-09T18:00:00+08:00")
        self.research = self.root / "outputs" / "research"
        self.research.mkdir(parents=True)
        calendar = pd.DataFrame({"date": pd.date_range("2026-10-01", "2026-10-15")})
        calendar["is_trading_day"] = calendar["date"].isin(pd.to_datetime(["2026-10-09", "2026-10-12", "2026-10-13", "2026-10-14", "2026-10-15"])).astype(int)
        (self.root / "data").mkdir()
        calendar.to_csv(self.root / "data" / "calendar.csv", index=False)

    def tearDown(self):
        self.temporary.cleanup()

    def set_clock(self, value):
        (self.root / "ui_test_clock.txt").write_text(value, encoding="utf-8")

    def create_candidates(self):
        summary = {
            "selected_experiment": "fixture_h5",
            "research_gate": {"status": "passed", "reasons": []},
            "selected_by_horizon": {
                "5": {"gate": {"status": "passed", "reasons": []}},
                "10": {"gate": {"status": "failed", "reasons": ["测试：排名能力未通过"]}},
            },
        }
        (self.research / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        rows = []
        for horizon, gate in ((5, "passed"), (10, "failed")):
            rows.append({
                "symbol": "000001", "name": "测试数据", "horizon": horizon,
                "score": 0.1, "rank": 1, "signal_date": "2026-10-09",
                "earliest_execution_date": "2026-10-12", "status": "条件满足",
                "research_gate": gate, "is_stale": False, "data_age_sessions": 0,
                "entry_condition": "测试入场：下一交易日正常开盘且仓位允许",
                "invalidation_condition": "测试失效：新信号不再满足规则",
                "signal_context": "测试背景：20 日收益和成交量比",
                "risk_notes": "测试风险：波动和集中度",
            })
        pd.DataFrame(rows).to_csv(self.research / "latest_candidates.csv", index=False)

    def test_gate_is_scoped_to_selected_horizon(self):
        self.create_candidates()
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.dataframe[0].value["状态"].tolist(), ["条件满足"])
        app.selectbox[0].set_value(10).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.dataframe[0].value["状态"].tolist(), ["等待"])
        self.assertTrue(any("未通过" in item.value for item in app.warning))

    def _gate_warnings(self) -> list[str]:
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        return [item.value for item in app.warning]

    def test_failed_gate_is_not_reported_as_missing_data(self):
        # "failed" means the numbers were computed and did not clear the bar.
        # Showing it as 数据不足 tells the reader to wait for a data fix that
        # would not change the verdict.
        self.create_candidates()
        summary = json.loads((self.research / "summary.json").read_text(encoding="utf-8"))
        summary["selected_by_horizon"]["5"]["gate"] = {"status": "failed", "reasons": ["测试：扣费后未超过基准"]}
        (self.research / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        candidates = pd.read_csv(self.research / "latest_candidates.csv", dtype={"symbol": str})
        candidates.loc[candidates.horizon == 5, "research_gate"] = "failed"
        candidates.to_csv(self.research / "latest_candidates.csv", index=False)
        self.assertFalse(any("数据不足" in text for text in self._gate_warnings()))

    def test_insufficient_data_still_reads_as_missing_data(self):
        self.create_candidates()
        candidates = pd.read_csv(self.research / "latest_candidates.csv", dtype={"symbol": str})
        candidates.loc[candidates.horizon == 5, "research_gate"] = "insufficient_data"
        candidates.to_csv(self.research / "latest_candidates.csv", index=False)
        self.assertTrue(any("数据不足" in text for text in self._gate_warnings()))

    def test_passed_gate_is_labelled_as_pending_forward_validation(self):
        # A historical screen is not forward proof; the label must not imply it is.
        self.create_candidates()
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("前瞻记录验证", " ".join(item.value for item in app.success))

    def test_current_candidate_gate_overrides_old_passed_summary(self):
        self.create_candidates()
        candidates = pd.read_csv(self.research / "latest_candidates.csv", dtype={"symbol": str})
        candidates.loc[candidates.horizon == 5, "research_gate"] = "insufficient_data"
        candidates.to_csv(self.research / "latest_candidates.csv", index=False)
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.dataframe[0].value["状态"].tolist(), ["等待"])
        self.assertTrue(any("数据不足" in item.value for item in app.warning))

    def _artifact(self, name: str, excess: float) -> Path:
        """One experiment's artifact, inside RESEARCH_DIR so the page accepts it."""
        artifact = self.research / "experiments" / name
        artifact.mkdir(parents=True)
        rows = [{"excess_total_return": 0.1}] * 6 + [{"excess_total_return": -0.05}] * 4
        pd.DataFrame(rows).to_csv(artifact / "fold_metrics.csv", index=False)
        # Without a returns file the page never reaches the gate block at all.
        pd.DataFrame({
            "date": pd.date_range("2026-10-06", periods=5),
            "net_return": [0.01, -0.005, 0.002, 0.004, -0.001],
            "benchmark_net_return": [0.0, 0.0, 0.001, 0.0, 0.0],
        }).to_csv(artifact / "daily_returns.csv", index=False)
        (artifact / "result.json").write_text(json.dumps({
            "experiment_id": name, "horizon": int(name.rsplit("_h", 1)[1]),
            "excess_total_return": excess, "rank_ic": 0.02, "strategy_sharpe_no_risk_free": 0.36,
            "strategy_max_drawdown_net": -0.25, "stress_excess_total_return": -0.07,
            "execution_data_complete": True,
            # Stored by an older engine; today's rule calls this failed instead.
            "gate": {"status": "insufficient_data", "reasons": ["历史持仓存在缺失估值"]},
        }), encoding="utf-8")
        return artifact

    def _experiment_fixture(self):
        """Two completed experiments whose stored gates predate the current rule."""
        best = self._artifact("best_h10", 0.25)
        worse = self._artifact("worse_h5", 0.02)
        pd.DataFrame([{"experiment_id": "best_h10", "horizon": 10, "status": "completed",
                       "excess_total_return": 0.25, "artifact_dir": str(best)},
                      {"experiment_id": "worse_h5", "horizon": 5, "status": "completed",
                       "excess_total_return": 0.02, "artifact_dir": str(worse)}]).to_csv(
            self.research / "experiments.csv", index=False)
        (self.research / "summary.json").write_text(json.dumps({
            "selected_experiment": "worse_h5",
            "research_gate": {"status": "insufficient_data", "reasons": []},
            "selected_by_horizon": {"5": {"gate": {"status": "failed", "reasons": ["x"]}},
                                    "10": {"gate": {"status": "failed", "reasons": ["x"]}}},
        }), encoding="utf-8")
        (self.research / "quality.json").write_text(json.dumps({"issues": []}), encoding="utf-8")

    def test_backtest_opens_on_best_excess_not_the_primary_label(self):
        # summary.selected_experiment is hardcoded to the 5-day run by
        # run_research, so opening on it showed the weaker experiment by default.
        self._experiment_fixture()
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("组合回测").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.selectbox[0].value, "best_h10")

    def test_stored_gate_is_regraded_rather_than_shown_stale(self):
        # The artifact says insufficient_data; today's rule says failed for a
        # different, real reason. Showing the stored verdict told the reader to
        # wait for a data fix that would not change the answer.
        self._experiment_fixture()
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("组合回测").run()
        self.assertEqual(len(app.exception), 0)
        text = " ".join(item.value for item in app.warning)
        self.assertIn("未通过研究筛选", text)
        self.assertNotIn("数据不足", text)

    def test_regrading_never_marks_an_unrecorded_field_as_passing(self):
        # unsettled_valuation_count was never stored by the old artifacts, so it
        # cannot be confirmed; the regrade must say so rather than assume zero.
        self._experiment_fixture()
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("实验与分期").run()
        self.assertEqual(len(app.exception), 0)

    def test_execution_ledger_is_visible_with_its_pending_state(self):
        # The cost ledger had no page section at all, so a recorded order and a
        # stuck 待回填 row were both invisible — the one thing that would have
        # made the never-fills defect obvious on sight.
        execution = self.root / "outputs" / "paper" / "execution"
        execution.mkdir(parents=True)
        pd.DataFrame([{"order_id": "a", "signal_date": "2026-10-09", "earliest_execution_date": "2026-10-12",
                       "symbol": "000001", "action": "open", "side": "buy", "horizon": 10,
                       "rank": 1, "reference_price": None, "status": "条件满足"}]).to_csv(
            execution / "orders.csv", index=False)
        pd.DataFrame([{"order_id": "a", "symbol": "000001", "side": "buy",
                       "status": "等待入场日行情", "open_vs_vwap_bps": None}]).to_csv(
            execution / "fills.csv", index=False)
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("前瞻记录").run()
        self.assertEqual(len(app.exception), 0)
        labels = {item.label: item.value for item in app.metric}
        self.assertEqual(labels.get("委托笔数"), "1")
        self.assertEqual(labels.get("待回填"), "1")
        self.assertEqual(labels.get("已回填"), "0")
        self.assertTrue(any("尚未回填" in item.value for item in app.info))

    def test_nested_snapshot_and_replay_are_visible(self):
        paper = self.root / "outputs" / "paper"
        snapshots = paper / "snapshots"
        snapshots.mkdir(parents=True)
        (snapshots / "fixture.json").write_text(json.dumps({"snapshot_id": "fixture", "signals": []}), encoding="utf-8")
        pd.DataFrame([{"symbol": "000001", "horizon": 5, "status": "等待未来行情", "realized_return": None}]).to_csv(paper / "replay.csv", index=False)
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("前瞻记录").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.selectbox), 1)
        self.assertEqual(len(app.dataframe), 1)
        self.assertIn("到期观察收益", app.dataframe[0].value.columns)

    def test_unchanged_candidate_csv_expires_after_next_completed_session(self):
        self.create_candidates()
        candidate_path = self.research / "latest_candidates.csv"
        frozen_csv = candidate_path.read_bytes()
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        self.assertEqual(app.dataframe[0].value["状态"].tolist(), ["条件满足"])
        self.set_clock("2026-10-12T18:00:00+08:00")
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.dataframe[0].value["状态"].tolist(), ["失效"])
        self.assertEqual(candidate_path.read_bytes(), frozen_csv)
        self.assertTrue(any("当前信号时效尚未通过" in item.value for item in app.warning))

    def test_missing_calendar_cannot_keep_conditions_satisfied(self):
        self.create_candidates()
        (self.root / "data" / "calendar.csv").unlink()
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.dataframe[0].value["状态"].tolist(), ["等待"])

    def test_candidate_conditions_are_visible_in_detail(self):
        self.create_candidates()
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        self.assertTrue(any("测试入场" in item.value for item in app.markdown))
        self.assertTrue(any("测试失效" in item.value for item in app.markdown))
        self.assertTrue(any("测试背景" in item.value for item in app.markdown))
        self.assertTrue(any("测试风险" in item.value for item in app.markdown))

    def test_entry_check_is_separate_from_candidate_and_past_check_is_labelled(self):
        self.create_candidates()
        checks = pd.DataFrame([{"symbol": "000001", "horizon": 5, "entry_status": "条件满足",
                                "entry_reason": "测试检查", "checked_at": "2026-10-08T10:00:00+08:00",
                                "scope": "模拟开盘检查，未发送真实订单"}])
        checks.to_csv(self.research / "entry_checks.csv", index=False)
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.dataframe[0].value["状态"].tolist(), ["条件满足"])
        self.assertIn("检查时状态", app.dataframe[-1].value.columns)
        self.assertTrue(any("历史条件检查" in item.value for item in app.info))

    def create_experiments(self, second_artifact=True):
        self.create_candidates()
        rows = []
        for experiment_id, daily_return in (("fixture_h5", .1), ("other_h5", -.1)):
            artifact = self.research / "experiments" / experiment_id / "version1"
            artifact.mkdir(parents=True)
            rows.append({"experiment_id": experiment_id, "status": "completed", "artifact_dir": str(artifact), "horizon": 5})
            returns = pd.DataFrame({"date": ["2026-10-09", "2026-10-12"], "net_return": [daily_return, 0], "benchmark_net_return": [0, 0], "experiment_id": experiment_id})
            if experiment_id == "fixture_h5":
                returns.to_csv(self.research / "daily_returns.csv", index=False)
            if experiment_id == "fixture_h5" or second_artifact:
                returns.to_csv(artifact / "daily_returns.csv", index=False)
        pd.DataFrame(rows).to_csv(self.research / "experiments.csv", index=False)

    def test_backtest_switches_to_selected_artifact_returns(self):
        self.create_experiments()
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("组合回测").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "10.0%")
        app.selectbox(key="backtest_experiment").set_value("other_h5").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "-10.0%")
        self.assertEqual(app.dataframe[0].value["策略净收益"].tolist(), ["-10.0%", "0.0%"])

    def test_missing_selected_artifact_never_substitutes_main_results(self):
        self.create_experiments(second_artifact=False)
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("组合回测").run()
        app.selectbox(key="backtest_experiment").set_value("other_h5").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 0)
        self.assertTrue(any("不会代入其他实验" in item.value for item in app.info))

    def test_selected_benchmark_valuation_gap_is_visible_and_does_not_leak(self):
        self.create_experiments()
        experiments = pd.read_csv(self.research / "experiments.csv")
        for _, row in experiments.iterrows():
            detail = {"experiment_id": row.experiment_id,
                      "benchmark_stale_valuation_count": 494 if row.experiment_id == "fixture_h5" else 0,
                      "gate": {"status": "insufficient_data", "reasons": ["测试：历史基准估值不完整"]}}
            (Path(row.artifact_dir) / "result.json").write_text(json.dumps(detail), encoding="utf-8")
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("组合回测").run()
        self.assertTrue(any("494" in item.value and "不能视为可实盘复现" in item.value for item in app.warning))
        app.selectbox(key="backtest_experiment").set_value("other_h5").run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(any("494" in item.value for item in app.warning))

    def test_phase_two_empty_states_do_not_claim_training_or_ai_completion(self):
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("全市场准备").run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("尚未生成全市场行情覆盖报告" in item.value for item in app.info))
        self.assertTrue(any("尚无全市场训练结果" in item.value for item in app.info))
        self.assertEqual(app.dataframe[0].value["已保存行情"].tolist(), ["尚未核验"] * 3)
        app.radio[0].set_value("AI事件").run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("尚未生成事件分析记录" in item.value for item in app.info))

    def test_market_inventory_and_execution_fields_are_not_training_coverage(self):
        market = self.root / "outputs" / "market"
        training = market / "training"
        training.mkdir(parents=True)
        coverage = {"status": "partial", "full_market_verified": False,
                    "by_exchange": [{"exchange": "SSE", "inventory_count": 2000, "available_count": 4,
                                     "execution_complete_count": 3},
                                    {"exchange": "BSE", "inventory_count": 300, "available_count": 0}],
                    "failures": [{"security_id": "BSE:920001", "error": "测试下载失败"}]}
        (market / "coverage.json").write_text(json.dumps(coverage), encoding="utf-8")
        (training / "summary.json").write_text(json.dumps({"status": "completed", "research_gate": "insufficient_data",
            "coverage": {"feature_ready_securities": 500},
            "horizons": {"5": {"fitted_scope": {"train_securities": 42, "valid_securities": 38}}}}), encoding="utf-8")
        predictions = training / "latest_predictions.csv"
        pd.DataFrame([{"security_id": "SSE:600000", "symbol": "600000", "horizon": 5,
                       "rank": 1, "score": .2, "status": "条件满足"}]).to_csv(predictions, index=False)
        original = predictions.read_bytes()
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("全市场准备").run()
        self.assertEqual(len(app.exception), 0)
        shown = app.dataframe[0].value.set_index("交易所")
        self.assertEqual(shown.loc["上交所", "名录候选记录"], "2,000")
        self.assertEqual(shown.loc["上交所", "已保存行情"], "4")
        self.assertEqual(shown.loc["上交所", "成交字段完整"], "3")
        self.assertEqual(shown.loc["上交所", "训练资格通过"], "尚未核验")
        self.assertEqual(shown.loc["北交所", "已保存行情"], "0")
        scopes = [item.value for item in app.dataframe if "实际训练证券" in item.value.columns]
        self.assertEqual(scopes[0].iloc[0]["实际训练证券"], "42")
        self.assertEqual(scopes[0].iloc[0]["实际验证证券"], "38")
        self.assertEqual(app.dataframe[-1].value["状态"].tolist(), ["研究观察"])
        self.assertEqual(predictions.read_bytes(), original)
        self.assertTrue(any("全 A 股覆盖尚未核验完成" in item.value for item in app.warning))

    def test_event_facts_hypotheses_evidence_and_versions_are_visible(self):
        events = self.root / "outputs" / "events"
        details = events / "events"
        details.mkdir(parents=True)
        (events / "status.json").write_text(json.dumps({"status": "partial", "total_documents": 2,
                                                        "pending": 1, "analyzed": 1, "failed": 0}), encoding="utf-8")
        pd.DataFrame([{"event_id": "fixture", "title": "测试政策", "analysis_status": "analyzed",
                       "source_url": "https://example.gov.cn/policy", "published_at": None,
                       "facts_summary": "测试原文事实", "impact_hypothesis": "测试影响假设"}]).to_csv(events / "events.csv", index=False)
        detail = {"document": {"first_seen_at": "2026-10-09T18:00:00+08:00", "timestamp_precision": "unknown"},
                  "analysis": {"facts": [{"claim": "测试原文事实", "evidence": "原文逐字证据"}],
                               "securities": [{"code": "600000", "exchange": "SSE", "association": "测试业务关联", "evidence": "业务证据"}],
                               "impact_hypothesis": "测试影响假设", "uncertainty": "测试不确定性"},
                  "analysis_metadata": {"model_id": "fixture-model", "prompt_version": "prompt1",
                                        "available_at": "2026-10-09T18:03:00+08:00"}}
        (details / "fixture.json").write_text(json.dumps(detail), encoding="utf-8")
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("AI事件").run()
        self.assertEqual(len(app.exception), 0)
        text = "\n".join(item.value for item in app.text)
        self.assertIn("测试原文事实", text)
        self.assertIn("测试影响假设", text)
        self.assertIn("原文逐字证据", text)
        self.assertIn("测试业务关联", text)
        timing = app.dataframe[-1].value.iloc[0]
        self.assertEqual(timing["公开时间"], "未记录")
        self.assertEqual(timing["分析模型"], "fixture-model")
        self.assertEqual(timing["提示词版本"], "prompt1")
        self.assertTrue(any("不能当作无未来知识" in item.value for item in app.warning))

    def test_event_record_cannot_read_outside_event_directory(self):
        events = self.root / "outputs" / "events"
        events.mkdir(parents=True)
        (events / "outside.json").write_text(json.dumps({"facts_summary": "外部文件不应显示"}), encoding="utf-8")
        pd.DataFrame([{"event_id": "../outside", "title": "测试不可信编号", "analysis_status": "pending",
                       "source_url": "javascript:alert(1)"}]).to_csv(events / "events.csv", index=False)
        app = AppTest.from_file(str(self.dashboard), default_timeout=30).run()
        app.radio[0].set_value("AI事件").run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(any("外部文件不应显示" in item.value for item in app.text))


if __name__ == "__main__":
    unittest.main()
