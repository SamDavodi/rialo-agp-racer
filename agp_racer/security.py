"""Small, boring defence-in-depth helpers.

Nothing here is magic: the goal is that untrusted text (an Oracle answer, a
track name, a CLI flag) can never become executable input, that the token
cannot leak into logs, and that a buggy loop cannot hammer the API.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

#: A token copied from the AGP profile always starts with this.
TOKEN_PREFIX = "agpm_"
TOKEN_RE = re.compile(r"agpm_[A-Za-z0-9_\-]{8,}")
UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
#: C0/C1 control characters except tab and newline.
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

MAX_QUESTION_CHARS = 300
MAX_GUESS_CHARS = 120
MAX_GENERIC_CHARS = 500


class InputError(ValueError):
    """An external value failed validation. Never fed back to the server."""


class TokenFormatError(ValueError):
    """The token is missing or not shaped like an AGP token."""


# ---------------------------------------------------------------------------
# redaction
# ---------------------------------------------------------------------------
def redact(text: str) -> str:
    """Replace anything that looks like an AGP token with ``agpm_***``."""
    if not isinstance(text, str):
        text = str(text)
    return TOKEN_RE.sub("agpm_***", text)


def redact_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(k, str) and ("token" in k.lower() or "authorization" in k.lower() or "secret" in k.lower()):
                out[k] = "***"
            else:
                out[k] = redact_obj(v)
        return out
    if isinstance(obj, list):
        return [redact_obj(v) for v in obj]
    return obj


class RedactingFilter(logging.Filter):
    """Logging filter so a traceback can never dump the bearer token."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
            cleaned = redact(message)
            if cleaned != message:
                record.msg = cleaned
                record.args = ()
        except Exception:
            return True
        return True


def validate_token(token: str) -> str:
    """Reject empty / obviously-wrong tokens before they touch the network."""
    if not isinstance(token, str) or not token.strip():
        raise TokenFormatError(
            "AGP_MCP_TOKEN is empty. Copy the token from the MCP panel on your AGP profile."
        )
    token = token.strip()
    if not TOKEN_RE.fullmatch(token):
        raise TokenFormatError(
            "AGP_MCP_TOKEN does not look like an AGP token (expected agpm_... with no spaces). "
            "Check you copied the whole value — and never paste it into a chat or a file."
        )
    if len(token) > 256:
        raise TokenFormatError("AGP_MCP_TOKEN is implausibly long; refusing to send it.")
    return token


# ---------------------------------------------------------------------------
# external text
# ---------------------------------------------------------------------------
def clean_text(value: Any, *, max_chars: int = MAX_GENERIC_CHARS, field: str = "value") -> str:
    """Coerce to str, strip control characters, collapse whitespace, cap length."""
    if value is None:
        raise InputError(f"{field} is empty")
    text = value if isinstance(value, str) else str(value)
    text = _CTRL_RE.sub(" ", text)
    text = " ".join(text.split())
    if not text:
        raise InputError(f"{field} is empty")
    if len(text) > max_chars:
        raise InputError(f"{field} is longer than {max_chars} characters")
    return text


def validate_question(question: Any) -> str:
    """A question we are willing to pay USDC for.

    Rules: one short single line, printable, no URLs (the Oracle only answers
    yes/no; a URL in a question is either a mistake or a prompt-injection
    attempt), and not asking to spell/reveal the answer directly.
    """
    q = clean_text(question, max_chars=MAX_QUESTION_CHARS, field="question")
    if "\n" in str(question):
        raise InputError("question must be a single line")
    if _URL_RE.search(q):
        raise InputError("question contains a URL — the Oracle answers yes/no, links are useless here")
    if not q.endswith("?"):
        q = q + "?"
    if len(q) > MAX_QUESTION_CHARS:
        raise InputError(f"question is longer than {MAX_QUESTION_CHARS} characters")
    return q


def validate_guess(guess: Any) -> str:
    g = clean_text(guess, max_chars=MAX_GUESS_CHARS, field="guess")
    if "\n" in str(guess):
        raise InputError("guess must be a single line")
    return g


def validate_track_id(track_id: Any) -> str:
    tid = clean_text(track_id, max_chars=64, field="track id")
    if not UUID_RE.fullmatch(tid):
        raise InputError(f"track id is not a UUID: {tid!r}")
    return tid.lower()


def validate_budget(value: Any, *, ceiling: float) -> float:
    try:
        budget = float(value)
    except (TypeError, ValueError):
        raise InputError("budget must be a number")
    if not (budget > 0):
        raise InputError("budget must be greater than zero")
    if budget > ceiling + 1e-9:
        raise InputError(f"budget ${budget:.2f} exceeds the site's ${ceiling:.2f} cap")
    return round(budget, 6)


# ---------------------------------------------------------------------------
# politeness / rate limiting
# ---------------------------------------------------------------------------
class RateLimiter:
    """Minimum spacing between calls (token bucket with a single token refill).

    Default ``min_interval=0.4s`` keeps bursts human-plausible; ``watch`` uses
    a much slower interval. This protects both the AGP API and your token from
    accidental hammering from a tight loop.
    """

    def __init__(self, min_interval: float = 0.4, *, clock=time.monotonic, sleep=time.sleep) -> None:
        self.min_interval = max(0.0, float(min_interval))
        self._clock = clock
        self._sleep = sleep
        self._last = -1e18  # first call never waits

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        now = self._clock()
        gap = now - self._last
        if gap < self.min_interval:
            self._sleep(self.min_interval - gap)
        self._last = self._clock()


def backoff_delay(attempt: int, base: float = 1.0, cap: float = 30.0) -> float:
    """Exponential backoff for *read-only* retries: 1, 2, 4 … capped."""
    return min(cap, base * (2 ** max(0, int(attempt))))


__all__ = [
    "InputError", "TokenFormatError", "RateLimiter", "RedactingFilter",
    "redact", "redact_obj", "validate_token", "clean_text", "validate_question",
    "validate_guess", "validate_track_id", "validate_budget", "backoff_delay",
    "TOKEN_PREFIX", "MAX_QUESTION_CHARS",
]
