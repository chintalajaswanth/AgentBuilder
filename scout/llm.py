"""Model access: one throttled client shared by every node.

Gemini's free tier allows roughly 15 requests a minute, and step 4 makes one
call per batch, so calls are spaced rather than fired. Retries are handled here
instead of by the LangChain client so the spacing and the backoff cannot fight
each other.
"""

from __future__ import annotations

import os
import random
import re
import threading
import time

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

MIN_INTERVAL = float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "4.0"))
BACKOFF_ATTEMPTS = 4
SCHEMA_ATTEMPTS = 2
# A rate limit that clears in an hour is not worth sleeping through mid-run.
USEFUL_WAIT_SECONDS = 90.0

RETRYABLE = (
    "429", "resource_exhausted", "500", "502", "503", "504",
    "unavailable", "deadline", "timeout", "overloaded", "rate limit",
)
SCHEMA_ERRORS = ("validation", "schema", "parse", "json", "invalid argument", "did not match")

_lock = threading.Lock()
_last_call = 0.0


class ModelUnavailable(RuntimeError):
    """The model cannot serve this run, and waiting it out is not an option."""


def _retry_wait(exc: Exception) -> float | None:
    """How long the API says to wait, when it bothers to say."""
    text = str(exc)
    match = re.search(r"retryDelay'?\s*:\s*'?(\d+(?:\.\d+)?)s", text)
    if match:
        return float(match.group(1))
    match = re.search(r"retry in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", text, re.IGNORECASE)
    if match:
        hours, minutes, seconds = (float(g or 0) for g in match.groups())
        return hours * 3600 + minutes * 60 + seconds
    return None


def _throttle() -> None:
    global _last_call
    with _lock:
        wait = _last_call + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def _mentions(exc: Exception, markers: tuple[str, ...]) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in markers)


def _is_retryable(exc: Exception) -> bool:
    return _mentions(exc, RETRYABLE)


def _is_schema_error(exc: Exception) -> bool:
    if isinstance(exc, (ValidationError, OutputParserException)):
        return True
    return _mentions(exc, SCHEMA_ERRORS)


def get_model() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY in .env before running the agent.")
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
        temperature=0,
        google_api_key=api_key,
        max_retries=0,
    )


def call_with_backoff(fn, *args):
    """Run one model call, spacing it and retrying on rate limits and 5xx."""
    last: Exception | None = None
    for attempt in range(BACKOFF_ATTEMPTS):
        _throttle()
        try:
            return fn(*args)
        except Exception as exc:
            if not _is_retryable(exc):
                raise
            wait = _retry_wait(exc)
            if wait is not None and wait > USEFUL_WAIT_SECONDS:
                raise ModelUnavailable(
                    f"The model is refusing calls and says to retry in {int(wait)}s, "
                    f"which is longer than this run should wait. {exc}"
                ) from exc
            last = exc
            if attempt < BACKOFF_ATTEMPTS - 1:
                time.sleep(min(60, 5 * 2**attempt) + random.uniform(0, 1))
    raise last if last else RuntimeError("model call failed")


def structured(schema: type[BaseModel], messages: list):
    """Get a validated object back, retrying once with the error as feedback.

    Gemini's native response schema is tried first; if the schema itself is
    rejected, the same object is requested through function calling instead.
    """
    model = get_model()
    last: Exception | None = None
    for method in ("json_schema", "function_calling"):
        bound = model.with_structured_output(schema, method=method)
        conversation = list(messages)
        for _ in range(SCHEMA_ATTEMPTS):
            try:
                return call_with_backoff(bound.invoke, conversation)
            except Exception as exc:
                if not _is_schema_error(exc) or _is_retryable(exc):
                    raise
                last = exc
                conversation = conversation + [
                    HumanMessage(
                        f"That reply did not match the required schema: {exc}. "
                        "Return a corrected object."
                    )
                ]
    raise last if last else RuntimeError("structured output failed")
