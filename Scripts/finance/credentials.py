"""Secrets that must not live in config.json, read from the OS credential store.

The Gmail app password is stored in Windows Credential Manager (or the platform keyring) under
service ``belperfi-finance`` and user ``gmail_app_password``. Add it once with the Credential Manager
UI (Windows Credentials > Add a generic credential: address ``belperfi-finance``, user name
``gmail_app_password``) or ``keyring.set_password``. Nothing here logs or returns the value except
to the caller that sends email.
"""

from __future__ import annotations

KEYRING_SERVICE = "belperfi-finance"
GMAIL_PASSWORD_USER = "gmail_app_password"


def gmail_app_password(configured: str | None = None) -> str | None:
    """Return the Gmail app password: config.json value if set (legacy), else the credential store."""
    if configured:
        return configured
    try:
        import keyring  # lazy: tests and machines without a keyring still import this module

        return keyring.get_password(KEYRING_SERVICE, GMAIL_PASSWORD_USER) or None
    except Exception:  # no backend, locked store: treat as not configured, never crash the run
        return None
