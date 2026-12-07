"""Per-run vacancy events in the shared SQLite journal."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

from . import activity

current_run = ContextVar("vacancy_run", default=None)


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
    return details


def duration(started):
    return round((perf_counter() - started) * 1000)
