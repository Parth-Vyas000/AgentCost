"""
Exponential-backoff retry helper for rate-limited API calls.
"""

import random
import time
from typing import Any, Callable


def is_retryable(exc: Exception) -> bool:
    """Return True if the exception looks like a transient / rate-limit error."""
    msg = str(exc).lower()
    retryable_patterns = [
        "429",
        "rate limit",
        "too many requests",
        "resource exhausted",
        "quota exceeded",
        "server error",
        "503",
        "502",
        "connection",
        "timeout",
    ]
    return any(pat in msg for pat in retryable_patterns)


def retry_with_backoff(
    fn: Callable[..., Any],
    *args: Any,
    max_retries: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    **kwargs: Any,
) -> Any:
    """
    Call *fn* with exponential backoff on retryable errors.

    Parameters
    ----------
    fn : callable
        The function to call.
    max_retries : int
        Maximum number of retry attempts.
    base_delay : float
        Initial delay in seconds (doubled each retry + jitter).
    max_delay : float
        Cap on delay between retries.

    Returns
    -------
    Whatever *fn* returns on success.

    Raises
    ------
    Exception
        The last exception if all retries are exhausted, or immediately
        if the error is not retryable.
    """
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if not is_retryable(exc) or attempt >= max_retries:
                raise
            delay = min(base_delay * (2 ** attempt) + random.uniform(0, 1), max_delay)
            time.sleep(delay)

    raise last_exc  # type: ignore[misc]
