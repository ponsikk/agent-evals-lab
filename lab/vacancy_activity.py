"""Per-run vacancy events in the shared SQLite journal."""

import re
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

from . import activity

current_run = ContextVar("vacancy_run", default=None)
RATE_LIMIT_SOURCES = {
    "openrouter_free_tier_per_minute": "лимит OpenRouter на бесплатные модели",
    "upstream_provider_shared_pool": "общий лимит провайдера модели",
}


@contextmanager
def observe(key):
    token = current_run.set(key)
    try:
        yield
    finally:
        current_run.reset(token)


def emit(actor, message, **details):
    activity.emit(current_run.get(), actor, message, details=details or None)


def failure(exc):
    details = {"тип": type(exc).__name__}
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        details["HTTP"] = status
    if status == 429:
        body = getattr(exc, "body", None)
        error = body.get("error", body) if isinstance(body, dict) else None
        metadata = error.get("metadata") if isinstance(error, dict) else None
        source = metadata.get("limit_source") if isinstance(metadata, dict) else None
        if isinstance(source, str) and source in RATE_LIMIT_SOURCES:
            details["источник_лимита"] = source
        response = getattr(exc, "response", None)
        retry_after = response.headers.get("Retry-After", "") if response is not None else ""
        if re.fullmatch(r"[0-9]{1,9}", retry_after.strip()):
            details["повтор_через_секунд"] = int(retry_after)
    return details


def duration(started):
    return round((perf_counter() - started) * 1000)
