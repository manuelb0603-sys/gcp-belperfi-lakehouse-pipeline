"""Send the weekly email through the Gmail API with a send-only OAuth sign-in (no app password).

The OAuth client (a Desktop app in the project's Google Cloud project, scope ``gmail.send`` only) and the
sign-in token live in the OS credential store (``finance.credentials``), never in config.json. Setup:
save the client's JSON once as ``.private/gmail_client_secret.json`` and run
``python Scripts/tools/gmail_signin.py``; the file is moved into the store and deleted.

The scheduled report never opens a browser: without a stored sign-in it stops with ``GmailAuthError``.
"""

from __future__ import annotations

import base64
import json
import logging
from email.message import Message
from pathlib import Path
from typing import Any, Callable

from . import credentials
from .settings import PROJECT_ROOT

log = logging.getLogger(__name__)

SCOPES = ("https://www.googleapis.com/auth/gmail.send",)
SEND_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"
CLIENT_NAME, TOKEN_NAME = "gmail_client_secret", "gmail_token"
CLIENT_FILE = PROJECT_ROOT / ".private" / "gmail_client_secret.json"
SIGN_IN_HINT = "run: .venv\\Scripts\\python.exe Scripts\\tools\\gmail_signin.py"


class GmailAuthError(RuntimeError):
    """No usable Gmail sign-in (or client) in the credential store."""


def _client_config(client_file: Path) -> dict:
    """The OAuth client from the store; a client JSON file, if present, replaces it and is then deleted."""
    if client_file.exists():
        raw = client_file.read_text(encoding="utf-8")
        _parse_client(raw)  # reject a wrong file before storing it
        credentials.put(CLIENT_NAME, raw)  # raises, keeping the file, unless it reads back
        client_file.unlink()
        return _parse_client(raw)
    raw = credentials.get(CLIENT_NAME)
    if not raw:
        raise GmailAuthError(f"No Gmail OAuth client: save its JSON as {client_file}, then {SIGN_IN_HINT}")
    return _parse_client(raw)


def _parse_client(raw: str) -> dict:
    try:
        client = json.loads(raw)
    except ValueError:
        raise GmailAuthError("The Gmail OAuth client JSON isn't valid; download it again (Desktop app client)") from None
    if not isinstance(client, dict) or "installed" not in client:
        raise GmailAuthError("The Gmail OAuth client must be a Desktop app client (its JSON has an 'installed' key)")
    return client


def token_to_store(creds_json: str) -> str:
    """Only the long-lived parts of the sign-in; the access token is fetched again on each run."""
    raw = json.loads(creds_json)
    return json.dumps({k: raw[k] for k in ("refresh_token", "client_id", "client_secret", "token_uri", "scopes")
                       if raw.get(k)})


def _stored_token() -> dict | None:
    raw = credentials.get(TOKEN_NAME)
    if not raw:
        return None
    try:
        info = json.loads(raw)
    except ValueError:
        log.warning("The stored Gmail sign-in was unreadable; sign in again")
        return None
    if not isinstance(info, dict) or not all(info.get(k) for k in ("refresh_token", "client_id", "client_secret")):
        return None
    return info


def has_sign_in() -> bool:
    """True when a complete sign-in is stored (no network call)."""
    try:
        return _stored_token() is not None
    except credentials.StoreError:
        return False


def load_credentials(*, interactive: bool = False, client_file: Path = CLIENT_FILE) -> Any:
    """Valid send-only credentials. Refreshes the stored sign-in; opens a browser only when interactive."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    if not credentials.available():
        raise GmailAuthError("No credential store is available (install keyring; on Windows it uses Credential Manager)")
    client = _client_config(client_file) if interactive else None  # scheduled runs never touch the client file
    info = _stored_token()
    creds = Credentials.from_authorized_user_info(info, list(SCOPES)) if info else None
    if creds is not None and not creds.valid and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception as error:  # revoked or expired sign-in
            log.warning("Gmail sign-in refresh failed: %s", type(error).__name__)
            creds = None
    if creds is None or not creds.valid:
        if not interactive:
            raise GmailAuthError(f"Gmail sign-in needed: {SIGN_IN_HINT}")
        from google_auth_oauthlib.flow import InstalledAppFlow

        # prompt=consent makes Google return a refresh token even if an earlier grant is still active.
        creds = InstalledAppFlow.from_client_config(client, list(SCOPES)).run_local_server(port=0, prompt="consent")
        stored = token_to_store(creds.to_json())
        if "refresh_token" not in json.loads(stored):
            raise GmailAuthError("Google returned no refresh token, so the sign-in can't be kept. Remove the app's "
                                 "access at myaccount.google.com/permissions, then sign in again.")
        credentials.put(TOKEN_NAME, stored)
    return creds


def raw_message(msg: Message) -> str:
    """The message in the Gmail API's base64url form."""
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


def send_message(msg: Message, *, creds: Any = None, session_factory: Callable[[Any], Any] | None = None) -> str:
    """Send through the Gmail API (to the message's To/Cc/Bcc headers); returns Gmail's message id."""
    if session_factory is None:
        from google.auth.transport.requests import AuthorizedSession as session_factory
    session = session_factory(creds if creds is not None else load_credentials())
    response = session.post(SEND_URL, json={"raw": raw_message(msg)}, timeout=60)
    if response.status_code >= 300:
        raise RuntimeError(f"Gmail API send failed with HTTP {response.status_code}")
    return response.json().get("id", "")
