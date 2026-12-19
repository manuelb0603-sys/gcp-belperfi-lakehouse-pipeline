"""Secrets kept in the operating system's credential store instead of files.

On Windows this is Credential Manager: one generic credential per secret, named ``belperfi-finance/<name>``.
Values are returned only to the caller that needs them; nothing here logs them, and errors carry only the
entry name. ``available()`` is False when keyring is missing or its backend stores nothing (fail or null).
"""

from __future__ import annotations

SERVICE = "belperfi-finance"


class StoreError(RuntimeError):
    """The credential store is missing, refused a read or write, or a value didn't read back."""


def _service(name: str) -> str:
    return f"{SERVICE}/{name}"


def _keyring():
    import keyring  # lazy: tests and machines without it still import this module
    from keyring.backends import fail, null

    if isinstance(keyring.get_keyring(), (fail.Keyring, null.Keyring)):
        raise ImportError("no working credential store backend")
    return keyring


def available() -> bool:
    try:
        _keyring()
        return True
    except Exception:
        return False


def get(name: str) -> str | None:
    try:
        return _keyring().get_password(_service(name), name) or None
    except ImportError:
        return None
    except Exception as error:
        raise StoreError(f"Couldn't read '{name}' from the credential store: {type(error).__name__}") from None


def put(name: str, value: str) -> None:
    """Save and read back; raises StoreError unless the store now holds exactly this value."""
    try:
        _keyring().set_password(_service(name), name, value)
    except ImportError:
        raise StoreError("No credential store is available (install keyring; on Windows it uses Credential Manager)") from None
    except Exception as error:
        raise StoreError(f"Couldn't save '{name}' to the credential store: {type(error).__name__}") from None
    if get(name) != value:
        raise StoreError(f"'{name}' didn't read back from the credential store")


def delete(name: str) -> None:
    try:
        _keyring().delete_password(_service(name), name)
    except Exception:
        pass
