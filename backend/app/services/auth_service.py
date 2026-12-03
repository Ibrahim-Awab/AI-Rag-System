"""
Demo login: one shared password, and a signed session cookie.

Why a cookie and not the browser's Basic Auth popup: the popup doesn't reliably
appear when the site is opened from a link in a new tab (the tab just keeps
loading), and in-app browsers (LinkedIn, etc.) handle it badly. A normal login
page works everywhere.

The cookie value is `<expiry>.<signature>`:
- expiry: Unix time after which the session is no longer valid;
- signature: HMAC-SHA256 of the expiry with a server-side key.
Nobody without the key can create a valid cookie or extend the expiry, so the
server stores no sessions at all: checking a cookie is one HMAC computation.
"""

import hashlib
import hmac
import secrets
import time

from app.core.config import Settings

COOKIE_NAME = "docqa_session"

# Used when SESSION_SECRET is empty: random per process, so sessions end on restart.
_PROCESS_SECRET = secrets.token_bytes(32)


def _key(settings: Settings) -> bytes:
    secret = settings.session_secret.get_secret_value()
    return secret.encode() if secret else _PROCESS_SECRET


def _sign(expires: int, settings: Settings) -> str:
    return hmac.new(_key(settings), str(expires).encode(), hashlib.sha256).hexdigest()


def password_matches(password: str, settings: Settings) -> bool:
    # compare_digest takes the same time however many characters match,
    # so response timing doesn't reveal how close a guess was.
    return hmac.compare_digest(password.encode(), settings.demo_password.get_secret_value().encode())


def create_session_token(settings: Settings, now: float | None = None) -> str:
    expires = int(now if now is not None else time.time()) + settings.session_days * 86400
    return f"{expires}.{_sign(expires, settings)}"


def is_valid_session(token: str | None, settings: Settings, now: float | None = None) -> bool:
    """True if login is disabled, or the token is correctly signed and not expired."""
    if not settings.auth_enabled:
        return True
    if not token:
        return False
    expires_text, _, signature = token.partition(".")
    if not expires_text.isdigit():
        return False
    expires = int(expires_text)
    if not hmac.compare_digest(signature, _sign(expires, settings)):
        return False
    return expires > (now if now is not None else time.time())
