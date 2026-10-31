from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import unittest

import numpy as np

from quant_stock.conditions import SHANGHAI, evaluate_entry


def signal(**extra):
    return {"symbol": "000001", "signal_date": "2026-10-26", "earliest_execution_date": "2026-10-27",
            "research_gate": "passed", "score": .01, "rank": 1, "is_stale": False,
            "status": "研究候选", **extra}


def quote(**extra):
    return {"symbol": "000001", "date": "2026-10-27", "raw_open": 10.0, "raw_preclose": 10.0,
            "tradestatus": 1, "is_st": 0, **extra}


def clock(day=27, hour=9, minute=30):
    return datetime(2026, 10, day, hour, minute, tzinfo=SHANGHAI)


class EntryConditionTests(unittest.TestCase):
    def test_success_is_only_a_paper_condition_and_never_an_order(self):
        result = evaluate_entry(signal(), quote(), clock())
        self.assertEqual(result["status"], "条件满足")
        self.assertTrue(result["execution_checked"])
        self.assertGreater(result["paper_quantity"], 0)
        self.assertIn("未发送真实订单", result["scope"])
        self.assertLessEqual(result["paper_required_cash"], 100_000)

    def test_preopen_candidate_does_not_read_future_quote(self):
        result = evaluate_entry(signal(), quote(raw_open=-100), clock(hour=9, minute=29))
        self.assertEqual(result["status"], "研究候选")
        self.assertFalse(result["execution_checked"])

    def test_day_before_execution_is_pending(self):
        result = evaluate_entry(signal(), None, clock(day=26, hour=18))
        self.assertEqual(result["status"], "研究候选")

    def test_expired_execution_window_requires_new_prediction(self):
        for as_of in (clock(hour=15), clock(day=28)):
            with self.subTest(as_of=as_of):
                self.assertEqual(evaluate_entry(signal(), quote(), as_of)["status"], "失效")

    def test_stale_signal_cannot_pass(self):
        self.assertEqual(evaluate_entry(signal(is_stale="True"), quote(), clock())["status"], "失效")
        self.assertEqual(evaluate_entry(signal(status="失效"), quote(), clock())["status"], "失效")

    def test_unpassed_research_and_negative_score_wait(self):
        for values in ({"research_gate": "failed"}, {"research_gate": "insufficient_data"},
                       {"score": -.01}, {"rank": 11}):
            with self.subTest(values=values):
                self.assertEqual(evaluate_entry(signal(**values), quote(), clock())["status"], "等待")

    def test_missing_and_mismatched_quotes_are_insufficient(self):
        for value in (None, quote(date="2026-10-26"), quote(symbol="000002"), quote(raw_open=np.nan),
                      quote(tradestatus=None), quote(is_st="unknown")):
            with self.subTest(value=value):
                self.assertEqual(evaluate_entry(signal(), value, clock())["status"], "数据不足")

    def test_invalid_execution_date_cannot_pass(self):
        for values in ({"earliest_execution_date": None}, {"signal_date": "2026-10-27"}):
            self.assertEqual(evaluate_entry(signal(**values), quote(), clock())["status"], "数据不足")

    def test_suspension_st_and_limit_up_all_wait(self):
        for value in (quote(tradestatus=0), quote(is_st=1), quote(raw_open=11)):
            with self.subTest(value=value):
                result = evaluate_entry(signal(), value, clock())
                self.assertEqual(result["status"], "等待")
                self.assertTrue(result["execution_checked"])

    def test_later_high_low_close_and_volume_do_not_affect_opening_check(self):
        original = evaluate_entry(signal(), quote(), clock())
        changed = evaluate_entry(signal(), quote(raw_close=100000, high=-10, low=99999, volume=0), clock())
        self.assertEqual(original, changed)

    def test_insufficient_cash_and_costs_prevent_buying_one_lot(self):
        result = evaluate_entry(signal(), quote(), clock(), {"max_cash_available": 1000})
        self.assertEqual(result["status"], "等待")
        self.assertEqual(result["paper_quantity"], 0)
        result = evaluate_entry(signal(), quote(), clock(), {"max_cash_available": 1010})
        self.assertEqual(result["status"], "条件满足")
        self.assertEqual(result["paper_quantity"], 100)
        self.assertLessEqual(result["paper_required_cash"], 1010)
        boundary = evaluate_entry(signal(), quote(), clock(), {"max_cash_available": 1005.5})
        self.assertEqual(boundary["paper_quantity"], 100)
        self.assertAlmostEqual(boundary["paper_required_cash"], 1005.5)

    def test_star_minimum_quantity_uses_conservative_two_hundred_lot(self):
        result = evaluate_entry(signal(symbol="688001"), quote(symbol="688001"), clock())
        self.assertEqual(result["status"], "条件满足")
        self.assertEqual(result["paper_quantity"] % 200, 0)
        self.assertEqual(result["paper_lot_size"], 200)

    def test_naive_time_is_shanghai_and_utc_matches(self):
        local = evaluate_entry(signal(), quote(), datetime(2026, 10, 27, 9, 30))
        utc = evaluate_entry(signal(), quote(), datetime(2026, 10, 27, 1, 30, tzinfo=timezone.utc))
        self.assertEqual(local, utc)

    def test_quote_available_in_future_is_not_used(self):
        result = evaluate_entry(signal(), quote(available_at="2026-10-27T10:00:00+08:00"), clock())
        self.assertEqual(result["status"], "数据不足")

    def test_inputs_are_not_mutated_and_invalid_policy_fails_closed(self):
        item, opening, policy = signal(), quote(), {"initial_cash": -1}
        before = deepcopy((item, opening, policy))
        self.assertEqual(evaluate_entry(item, opening, clock(), policy)["status"], "数据不足")
        self.assertEqual((item, opening, policy), before)


if __name__ == "__main__":
    unittest.main()
