"""Gmail send-only OAuth: secrets in a fake credential store, a fake Gmail endpoint; nothing real is read or sent."""
import base64
import email
import json
import sys
import tempfile
import types
import unittest
from email.mime.text import MIMEText
from pathlib import Path
from unittest import mock

from finance import credentials, email_delivery, gmail_oauth

CLIENT = json.dumps({"installed": {"client_id": "made-up-id", "client_secret": "made-up-secret",
                                   "token_uri": "https://oauth2.googleapis.com/token"}})


class FakeStore:
    def __init__(self, backend="vault", refuse=False):
        self.values, self.backend, self.refuse = {}, backend, refuse

    def patch(self):
        keyring = types.ModuleType("keyring")
        backends = types.ModuleType("keyring.backends")
        fail, null = types.ModuleType("keyring.backends.fail"), types.ModuleType("keyring.backends.null")
        fail.Keyring, null.Keyring = type("F", (), {}), type("N", (), {})
        backends.fail, backends.null, keyring.backends = fail, null, backends
        keyring.get_keyring = lambda: null.Keyring() if self.backend == "null" else object()

        def set_password(service, name, value):
            if self.refuse:
                raise OSError("made-up-secret-value")
            self.values[(service, name)] = value

        keyring.set_password = set_password
        keyring.get_password = lambda service, name: self.values.get((service, name))
        keyring.delete_password = lambda service, name: self.values.pop((service, name), None)
        return mock.patch.dict(sys.modules, {"keyring": keyring, "keyring.backends": backends,
                                             "keyring.backends.fail": fail, "keyring.backends.null": null})

    def put(self, name, value):
        self.values[(f"{credentials.SERVICE}/{name}", name)] = value

    def stored(self, name):
        return self.values.get((f"{credentials.SERVICE}/{name}", name))


class CredentialStoreTests(unittest.TestCase):
    def test_put_reads_back_and_errors_hide_the_value(self):
        store = FakeStore()
        with store.patch():
            credentials.put("gmail_token", "v")
            self.assertEqual(store.stored("gmail_token"), "v")
        with FakeStore(refuse=True).patch(), self.assertRaises(credentials.StoreError) as raised:
            credentials.put("gmail_token", "made-up-secret-value")
        self.assertNotIn("made-up-secret-value", str(raised.exception))

    def test_null_or_missing_backend_is_no_store(self):
        with FakeStore(backend="null").patch():
            self.assertFalse(credentials.available())
        with mock.patch.dict(sys.modules, {"keyring": None}):
            self.assertFalse(credentials.available())
            self.assertIsNone(credentials.get("gmail_token"))


class SignInTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.client_file = Path(self.tmp.name) / "gmail_client_secret.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_client_file_moves_into_the_store_and_is_deleted(self):
        self.client_file.write_text(CLIENT, encoding="utf-8")
        store = FakeStore()
        with store.patch():
            self.assertIn("installed", gmail_oauth._client_config(self.client_file))
        self.assertFalse(self.client_file.exists())
        self.assertEqual(store.stored("gmail_client_secret"), CLIENT)

    def test_a_web_client_is_rejected_and_its_file_kept(self):
        self.client_file.write_text(json.dumps({"web": {}}), encoding="utf-8")
        with FakeStore().patch(), self.assertRaises(gmail_oauth.GmailAuthError):
            gmail_oauth._client_config(self.client_file)
        self.assertTrue(self.client_file.exists())

    def test_scheduled_run_never_opens_a_browser(self):
        with FakeStore().patch(), mock.patch("google_auth_oauthlib.flow.InstalledAppFlow") as flow:
            with self.assertRaises(gmail_oauth.GmailAuthError) as raised:
                gmail_oauth.load_credentials(interactive=False, client_file=self.client_file)
        flow.assert_not_called()
        self.assertIn("gmail_signin.py", str(raised.exception))

    def test_scheduled_run_leaves_a_client_file_alone(self):
        self.client_file.write_text("{not json", encoding="utf-8")
        with FakeStore().patch(), self.assertRaises(gmail_oauth.GmailAuthError) as raised:
            gmail_oauth.load_credentials(interactive=False, client_file=self.client_file)
        self.assertIn("sign-in needed", str(raised.exception))
        self.assertTrue(self.client_file.exists())

    def test_sign_in_without_a_refresh_token_is_refused_not_stored(self):
        self.client_file.write_text(CLIENT, encoding="utf-8")
        store = FakeStore()
        fake_creds = mock.Mock()
        fake_creds.to_json.return_value = json.dumps({"token": "t", "client_id": "c", "client_secret": "s"})
        with store.patch(), mock.patch("google_auth_oauthlib.flow.InstalledAppFlow") as flow:
            flow.from_client_config.return_value.run_local_server.return_value = fake_creds
            with self.assertRaises(gmail_oauth.GmailAuthError):
                gmail_oauth.load_credentials(interactive=True, client_file=self.client_file)
            flow.from_client_config.return_value.run_local_server.assert_called_once_with(port=0, prompt="consent")
        self.assertIsNone(store.stored("gmail_token"))

    def test_has_sign_in_needs_a_complete_token(self):
        store = FakeStore()
        with store.patch():
            self.assertFalse(gmail_oauth.has_sign_in())
            store.put("gmail_token", json.dumps({"refresh_token": "r"}))
            self.assertFalse(gmail_oauth.has_sign_in())
            store.put("gmail_token", "{not json")
            self.assertFalse(gmail_oauth.has_sign_in())
            store.put("gmail_token", json.dumps({"refresh_token": "r", "client_id": "c", "client_secret": "s"}))
            self.assertTrue(gmail_oauth.has_sign_in())

    def test_only_long_lived_token_fields_are_stored(self):
        full = {"token": "a" * 2048, "refresh_token": "1//r", "client_id": "c", "client_secret": "s",
                "token_uri": "u", "scopes": list(gmail_oauth.SCOPES), "expiry": "2026-12-19T00:00:00Z"}
        stored = json.loads(gmail_oauth.token_to_store(json.dumps(full)))
        self.assertEqual(set(stored), {"refresh_token", "client_id", "client_secret", "token_uri", "scopes"})

    def test_only_the_send_scope_is_requested(self):
        self.assertEqual(gmail_oauth.SCOPES, ("https://www.googleapis.com/auth/gmail.send",))


class SendTests(unittest.TestCase):
    def _session(self, status=200):
        posted = []

        class Session:
            def __init__(self, creds):
                self.creds = creds

            def post(self, url, json=None, timeout=None):
                posted.append((url, json))
                return types.SimpleNamespace(status_code=status, json=lambda: {"id": "made-up-id"})

        return Session, posted

    def test_message_is_posted_as_base64url_to_the_send_endpoint(self):
        Session, posted = self._session()
        msg = MIMEText("hello")
        msg["From"], msg["To"], msg["Subject"] = "s@example.com", "r@example.com", "Weekly"
        self.assertEqual(gmail_oauth.send_message(msg, creds=object(), session_factory=Session), "made-up-id")
        url, body = posted[0]
        self.assertEqual(url, gmail_oauth.SEND_URL)
        parsed = email.message_from_bytes(base64.urlsafe_b64decode(body["raw"]))
        self.assertEqual((parsed["To"], parsed["Subject"]), ("r@example.com", "Weekly"))

    def test_http_error_raises_without_body(self):
        Session, _ = self._session(status=403)
        with self.assertRaises(RuntimeError) as raised:
            gmail_oauth.send_message(MIMEText("x"), creds=object(), session_factory=Session)
        self.assertIn("403", str(raised.exception))

    def test_send_email_uses_gmail_oauth_and_takes_no_password(self):
        msg = email_delivery.build_email_message("s@example.com", "r@example.com", "<p>report</p>", "report")
        with mock.patch("finance.gmail_oauth.send_message") as send:
            email_delivery.send_email("s@example.com", ["r@example.com"], msg)
        send.assert_called_once_with(msg)


class WeeklyPreflightTests(unittest.TestCase):
    def _run(self, dry_run, signed_in):
        from reports import weekly_report as weekly
        config = {"email_sender": "s@example.com", "email_listings": ["r@example.com"], "project_name": "p",
                  "model_server_url": "http://h:11434", "model_name": "m", "dry_run": dry_run,
                  "report_mode": "agent"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with mock.patch.object(gmail_oauth, "has_sign_in", return_value=signed_in), \
                 mock.patch.object(weekly, "open_report_memory") as memory, \
                 mock.patch.object(weekly, "run_agent_weekly_report"), \
                 mock.patch("builtins.print") as printed:
                weekly.run_weekly_report(path)
        return memory, printed

    def test_email_on_without_sign_in_stops_before_any_model_call(self):
        memory, printed = self._run(dry_run=False, signed_in=False)
        memory.assert_not_called()
        self.assertIn("gmail_signin.py", " ".join(str(c) for c in printed.call_args_list))

    def test_dry_run_needs_no_sign_in(self):
        memory, _ = self._run(dry_run=True, signed_in=False)
        memory.assert_called_once()


if __name__ == "__main__":
    unittest.main()
