"""The account file decides which BaoStock identity a run logs in as.

``bs.login()`` defaults to ``user_id="anonymous"``, shared by every caller of
the free endpoint. A blacklist on that account therefore blocks everyone who
has not configured their own: measured 2026-10-29, the anonymous account was
blocked from both a domestic and an overseas exit IP, because the provider bans
the account rather than the address.

Two properties matter and they pull in opposite directions:

* a configured account must actually be used, or the point is lost;
* an absent or half-filled file must fall back to the SDK default, so an
  unconfigured checkout behaves exactly as it did before this existed.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quant_stock import data


class AccountFileTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "baostock_account.txt"
        patcher = patch.object(data, "ACCOUNT_FILE", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, text: str) -> None:
        self.path.write_text(text, encoding="utf-8")

    def test_a_configured_account_is_used(self):
        """Asserted on the call, not only on the parser.

        A first version of this test checked ``baostock_credentials()`` alone,
        which kept passing when ``baostock_login`` was mutated to ignore it —
        the parser was right and the login never asked. The property that
        matters is the credential reaching ``bs.login``.
        """
        self.write("user_id=alice\npassword=s3cret\n")
        self.assertEqual(data.baostock_credentials(),
                         {"user_id": "alice", "password": "s3cret"})
        with patch.object(data, "bs") as fake:
            data.baostock_login()
        fake.login.assert_called_once_with(user_id="alice", password="s3cret")

    def test_an_absent_file_falls_back_to_the_sdk_default(self):
        self.assertEqual(data.baostock_credentials(), {})
        with patch.object(data, "bs") as fake:
            data.baostock_login()
        fake.login.assert_called_once_with()

    def test_a_half_filled_file_falls_back_instead_of_logging_in_anonymously(self):
        """user filled in but password blank: do not send an empty password."""
        self.write("user_id=alice\npassword=\n")
        self.assertEqual(data.baostock_credentials(), {})

    def test_comments_and_blank_lines_are_ignored(self):
        self.write("# 账号文件\n\nuser_id=alice\npassword=pw\n")
        self.assertEqual(data.baostock_credentials(),
                         {"user_id": "alice", "password": "pw"})

    def test_values_containing_equals_survive(self):
        """A password may contain '='; only the first one separates the key."""
        self.write("user_id=alice\npassword=a=b=c\n")
        self.assertEqual(data.baostock_credentials()["password"], "a=b=c")

    def test_a_blacklist_message_points_at_the_account_not_the_network(self):
        """The advice has to be right: an IP change does not lift an account ban."""
        from types import SimpleNamespace
        with self.assertRaises(data.ProviderBlocked) as caught:
            data._login_or_raise(SimpleNamespace(error_code="10001011", error_msg="黑名单用户"))
        self.assertIn("换账号", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
