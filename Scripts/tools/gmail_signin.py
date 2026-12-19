"""One-time Gmail sign-in for the weekly report (send-only scope), stored in Windows Credential Manager.

Usage, from the project root:
    .venv\\Scripts\\python.exe Scripts\\tools\\gmail_signin.py             # sign in (opens the browser)
    .venv\\Scripts\\python.exe Scripts\\tools\\gmail_signin.py --test-send # also email a short test to email_sender

Before the first run, save the OAuth Desktop client's JSON as .private/gmail_client_secret.json; it moves into
the credential store and the file is deleted.
"""

from __future__ import annotations

import argparse
import sys
from email.mime.text import MIMEText
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finance import gmail_oauth  # noqa: E402
from finance.settings import DEFAULT_CONFIG_PATH, ReportSettings, load_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test-send", action="store_true", help="email a short test message to email_sender")
    args = parser.parse_args(argv)
    try:
        creds = gmail_oauth.load_credentials(interactive=True)
    except gmail_oauth.GmailAuthError as error:
        print(error)
        return 1
    print("Gmail sign-in is stored in Windows Credential Manager (send-only).")
    if args.test_send:
        sender = ReportSettings.from_config(load_config(DEFAULT_CONFIG_PATH)).email_sender
        if not sender:
            print("email_sender is missing from config.json; no test sent.")
            return 1
        msg = MIMEText("Test from the finance weekly report: Gmail OAuth sending works.")
        msg["From"], msg["To"], msg["Subject"] = sender, sender, "Finance report: Gmail sign-in test"
        gmail_oauth.send_message(msg, creds=creds)
        print("Test email sent to email_sender.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
