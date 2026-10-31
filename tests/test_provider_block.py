"""A blocked account must not look like a bad network day.

BaoStock answers a blacklisted account with ``10001011 BSERR_BLACKLIST_USER``.
That arrives as an ordinary login failure — the same shape as a dropped
connection — so a run that only distinguishes "worked" from "did not" will
retry it forever and report it as a transient outage.

Measured 2026-10-29: a concurrency probe issued ~60 logins, the account landed
on the blacklist, and every subsequent run failed with that code for over half
an hour while reading like a network problem. The distinction is worth a type
because it decides whether tomorrow's run should even be attempted.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from quant_stock import data


def _failed(code: str, message: str = "拒绝"):
    return SimpleNamespace(error_code=code, error_msg=message)


class ProviderBlockTest(unittest.TestCase):
    def test_a_blacklisted_account_raises_a_distinct_type(self):
        with self.assertRaises(data.ProviderBlocked) as caught:
            data._login_or_raise(_failed("10001011", "黑名单用户"))
        self.assertIn("黑名单", str(caught.exception))
        self.assertIn("换数据源", str(caught.exception), (
            "the message must say what to do; 'login failed' invites a retry loop"))

    def test_a_wrong_password_is_also_permanent(self):
        with self.assertRaises(data.ProviderBlocked):
            data._login_or_raise(_failed("10001002"))

    def test_a_transient_failure_stays_a_plain_connection_error(self):
        """``10002002`` is a real connection failure; it must stay retryable."""
        with self.assertRaises(ConnectionError) as caught:
            data._login_or_raise(_failed("10002002", "网络连接失败"))
        self.assertNotIsInstance(caught.exception, data.ProviderBlocked)

    def test_provider_blocked_is_still_a_connection_error(self):
        """Existing ``except ConnectionError`` callers must keep catching it."""
        self.assertTrue(issubclass(data.ProviderBlocked, ConnectionError))

    def test_a_successful_login_returns_nothing(self):
        self.assertIsNone(data._login_or_raise(_failed("0", "")))

    def test_download_many_stops_on_a_block_instead_of_one_failure_per_symbol(self):
        """A blocked account fails every symbol; recording 66 identical lines buries the cause."""
        with patch.object(data.bs, "login", return_value=_failed("10001011")), \
             patch.object(data, "_close_baostock_session"):
            with self.assertRaises(data.ProviderBlocked):
                data.download_many(["000001", "000002"], "20240101", "20240131",
                                   provider="baostock")


if __name__ == "__main__":
    unittest.main()
