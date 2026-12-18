import sys
import types
import unittest
from unittest import mock

from finance import credentials


class GmailAppPasswordTests(unittest.TestCase):
    def _fake_keyring(self, value=None, error=None):
        fake = types.ModuleType("keyring")
        def get_password(service, user):
            if error:
                raise error
            self.assertEqual((service, user), ("belperfi-finance", "gmail_app_password"))
            return value
        fake.get_password = get_password
        return mock.patch.dict(sys.modules, {"keyring": fake})

    def test_config_value_wins_without_touching_the_store(self):
        with self._fake_keyring(error=AssertionError("store must not be read")):
            self.assertEqual(credentials.gmail_app_password("from-config"), "from-config")

    def test_reads_credential_store_when_config_is_empty(self):
        with self._fake_keyring(value="from-store"):
            self.assertEqual(credentials.gmail_app_password(""), "from-store")
            self.assertEqual(credentials.gmail_app_password(None), "from-store")

    def test_missing_or_broken_store_means_not_configured(self):
        with self._fake_keyring(value=None):
            self.assertIsNone(credentials.gmail_app_password(None))
        with self._fake_keyring(error=RuntimeError("no backend")):
            self.assertIsNone(credentials.gmail_app_password(None))


if __name__ == "__main__":
    unittest.main()
