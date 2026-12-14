"""Per-run vacancy events in the shared SQLite journal."""

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter

from . import activity

current_run = ContextVar("vacancy_run", default=None)
current_budget = ContextVar("vacancy_budget", default=None)
RATE_LIMIT_SOURCES = {
    "openrouter_free_tier_per_minute": "лимит OpenRouter на бесплатные модели",
    "upstream_provider_shared_pool": "общий лимит провайдера модели",
}


class ExperimentStopped(Exception):
    """Stop the series before sending another request."""


class ConnectionInterrupted(ExperimentStopped):
    """Model connection failed after the last retry."""


@dataclass
class Budget:
    limit: int
    used: int = 0
    incomplete: bool = False
    stopped: bool = False
    lost_requests: int = 0
    calls: list[tuple[str, int]] = field(default_factory=list)

    def check(self):
        if self.stopped:
            raise ExperimentStopped("Серия остановлена пользователем.")
        if self.incomplete:
            raise ExperimentStopped("Модель не сообщила полный расход токенов.")
        if self.used >= self.limit:
            raise ExperimentStopped("Достигнут порог токенов.")

    def record(self, usage, schema=""):
        inputs = usage.get("input_tokens")
        outputs = usage.get("output_tokens")
        if inputs is None or outputs is None or not (inputs or outputs):
            self.incomplete = True
        tokens = (inputs or 0) + (outputs or 0)
        self.used += tokens
        self.calls.append((schema, tokens))


@contextmanager
def observe(key, budget=None):
    token = current_run.set(key)
    budget_token = current_budget.set(budget)
    try:
        yield
    finally:
        current_budget.reset(budget_token)
        current_run.reset(token)


def emit(actor, message, **details):
    activity.emit(current_run.get(), actor, message, details=details or None)


def failure(exc):
    details = {"тип": type(exc).__name__}
    if exc.__cause__:
        details["причина"] = type(exc.__cause__).__name__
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
