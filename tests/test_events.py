from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from quant_stock import events

ROOT = Path(__file__).resolve().parents[1]
TEXT = "监管部门正式发布相关规则，要求提高上市公司信息披露质量。" * 8
URL = "https://www.csrc.gov.cn/csrc/example/content.shtml"


class EventTests(unittest.TestCase):
    def test_official_url_validation_prevents_local_and_foreign_redirect_targets(self):
        self.assertEqual(events.trusted_url(URL + "#body"), URL)
        for url in ("http://www.csrc.gov.cn/a", "https://127.0.0.1/a", "https://csrc.gov.cn.evil.test/a",
                    "https://user:pass@www.csrc.gov.cn/a", "https://www.csrc.gov.cn:8501/a"):
            with self.assertRaises(ValueError, msg=url):
                events.trusted_url(url)

    def test_unknown_date_is_not_backfilled_and_identical_text_is_deduplicated(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as folder:
            root = Path(folder)
            first = events.import_text(TEXT, title="规则发布", source_url=URL, root=root)
            second = events.import_text(TEXT, title="重复转载", source_url=URL + "?copy=1", root=root)
            self.assertEqual(first["event_id"], second["event_id"])
            self.assertIsNone(first["published_at"])
            self.assertEqual(first["timestamp_precision"], "unknown")
            self.assertEqual(first["available_at"], first["first_seen_at"])
            self.assertTrue(first["forward_only"])
            self.assertEqual(events.rebuild(root=root)["total_documents"], 1)
            self.assertEqual(len(list((root / "data/events/observations").glob("*.json"))), 2)

    def test_revision_preserves_original_and_links_superseded_event(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as folder:
            root = Path(folder)
            first = events.import_text(TEXT, title="规则发布", source_url=URL, root=root)
            before = (root / "data/events/records" / f"{first['event_id']}.json").read_bytes()
            revised = events.import_text(TEXT + "新增修订说明。", title="修订", source_url=URL, root=root)
            self.assertNotEqual(first["event_id"], revised["event_id"])
            self.assertEqual(revised["supersedes_event_id"], first["event_id"])
            self.assertEqual(before, (root / "data/events/records" / f"{first['event_id']}.json").read_bytes())

    def test_date_only_publication_cannot_be_used_that_morning(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as folder:
            root = Path(folder)
            (root / "data").mkdir()
            pd.DataFrame({"date": ["2026-10-23", "2026-10-24", "2026-10-25", "2026-10-26"],
                          "is_trading_day": [1, 0, 0, 1]}).to_csv(root / "data/calendar.csv", index=False)
            document = {"published_at": "2026-10-23", "timestamp_precision": "date",
                        "first_seen_at": "2026-10-23T08:00:00+08:00"}
            boundary = events.availability(document, root=root)
            self.assertEqual(boundary, "2026-10-26T09:30:00+08:00")
            late = events.availability(document, "2026-10-27T10:00:00+08:00", root=root)
            self.assertEqual(late, "2026-10-27T10:00:00+08:00")

    def test_api_credential_environment_is_refused_without_calling_codex(self):
        with patch.dict(os.environ, {"CODEX_API_KEY": "test-only-placeholder"}):
            with patch.object(events.subprocess, "run") as command:
                with self.assertRaises(RuntimeError):
                    events.subscription_check()
                command.assert_not_called()

    def test_evidence_and_ticker_mappings_must_be_in_the_original(self):
        item = {"event_id": "one", "event_type": "监管", "facts": [{"claim": "披露质量要求", "evidence": "提高上市公司信息披露质量"}],
                "securities": [], "industries": [], "impact_hypothesis": "可能改善信息透明度", "uncertainty": "无法据此确定收益方向",
                "extraction_confidence": "high", "effective_from": None, "expires_at": None}
        self.assertEqual(events.validate_analysis({"events": [item]}, {"one": TEXT})["one"], item)
        unsupported = json.loads(json.dumps(item))
        unsupported["facts"][0]["evidence"] = "保证股价上涨"
        with self.assertRaises(ValueError):
            events.validate_analysis({"events": [unsupported]}, {"one": TEXT})
        unsupported = json.loads(json.dumps(item))
        unsupported["securities"] = [{"code": "600000", "exchange": "SSE", "association": "猜测关联", "evidence": "提高上市公司信息披露质量"}]
        with self.assertRaises(ValueError):
            events.validate_analysis({"events": [unsupported]}, {"one": TEXT})
        with self.assertRaises(ValueError):
            events.validate_analysis({"events": [item, item]}, {"one": TEXT})

    def test_failed_analysis_retains_pending_document_and_immutable_attempt(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as folder:
            root = Path(folder)
            doc = events.import_text(TEXT, title="规则发布", source_url=URL, root=root)
            record = root / "data/events/records" / f"{doc['event_id']}.json"
            before = record.read_bytes()
            with patch.object(events, "subscription_check", side_effect=RuntimeError("quota unavailable")):
                status = events.analyze(root=root)
            self.assertEqual(status["pending"], 1)
            self.assertEqual(status["analyzed"], 0)
            self.assertEqual(status["failed"], 1)
            self.assertEqual(before, record.read_bytes())
            self.assertEqual(len(list((root / "outputs/events/attempts").glob("*/*.json"))), 1)

    def test_app_analysis_records_declared_backend_without_claiming_cli_success(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as folder:
            root = Path(folder)
            doc = events.import_text(TEXT, title="规则发布", source_url=URL, root=root)
            item = {"event_id": doc["event_id"], "event_type": "监管", "facts": [{"claim": "披露要求", "evidence": "提高上市公司信息披露质量"}],
                    "securities": [], "industries": [], "impact_hypothesis": "可能改善信息透明度", "uncertainty": "不能确定收益影响",
                    "extraction_confidence": "high", "effective_from": None, "expires_at": None}
            with patch.object(events, "subscription_check") as auth:
                status = events.import_analysis({"events": [item]}, model_id="app-task-model-not-reported", root=root)
                auth.assert_not_called()
            self.assertEqual(status["analyzed"], 1)
            self.assertEqual(status["subscription_auth_status"], "app_task_provenance_declared")
            view = json.loads((root / "outputs/events/events" / f"{doc['event_id']}.json").read_text(encoding="utf-8"))
            self.assertEqual(view["analysis_metadata"]["backend"], "codex_app_task")
            self.assertGreaterEqual(pd.Timestamp(view["analysis_metadata"]["available_at"]), pd.Timestamp(doc["first_seen_at"]))

    def test_tampered_source_cannot_be_used_for_imported_analysis(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as folder:
            root = Path(folder)
            doc = events.import_text(TEXT, title="规则发布", source_url=URL, root=root)
            Path(doc["text_path"]).write_text(TEXT + "篡改", encoding="utf-8")
            with self.assertRaises(ValueError):
                events.import_analysis({"events": [{"event_id": doc["event_id"]}]}, model_id="app", root=root)
            self.assertEqual(events.rebuild(root=root)["pending"], 1)

    def test_automatic_attempts_are_bounded_and_empty_queue_does_not_invoke_codex(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as folder:
            root = Path(folder)
            with patch.object(events, "subscription_check") as auth:
                self.assertEqual(events.analyze(root=root)["total_documents"], 0)
                auth.assert_not_called()
            events.import_text(TEXT, title="规则发布", source_url=URL, root=root)
            with patch.object(events, "subscription_check", side_effect=RuntimeError("unavailable")) as auth:
                events.analyze(root=root)
                events.analyze(root=root)
                events.analyze(root=root)
                self.assertEqual(auth.call_count, 2)


if __name__ == "__main__":
    unittest.main()
