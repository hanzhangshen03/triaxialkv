"""Shared retry policy for outbound LLM API calls.

Retrying only pays off for *transient* failures.  A deterministic rejection —
413 payload too large, 400 malformed request, 401/403 auth, 404 unknown model —
fails identically on every attempt, so re-sending an unchanged payload burns
wall-clock without ever converging.  A single 413 from the visual judge used to
cost 30 retries: ~4 minutes of backoff plus 31 uploads of a payload big enough
to be rejected in the first place.
"""

from __future__ import annotations

# Transient: the same payload may well succeed on a later attempt.
RETRYABLE_STATUS = frozenset(
    {408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 524, 529}
)

PAYLOAD_TOO_LARGE = 413


def status_of(exc: BaseException) -> int | None:
    """Best-effort HTTP status extraction from an OpenAI SDK / httpx exception."""
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, bool):  # bool is an int subclass; never a status
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def is_retryable(exc: BaseException) -> bool:
    """True when re-sending the identical request could plausibly succeed."""
    status = status_of(exc)
    if status is not None:
        return status in RETRYABLE_STATUS
    # No HTTP status: connection reset, read timeout, or an unparseable
    # completion.  All genuinely transient — retry those.
    return True
