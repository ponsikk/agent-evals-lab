"""Synthetic profiles with independently specified adaptation expectations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class VacancyCase:
    key: str
    vacancy: str
    facts: tuple[str, ...]
    expected: str
    required_terms: tuple[str, ...]
    expected_statuses: tuple[tuple[str, str], ...]


CASES = (
    VacancyCase(
        key="backend-api",
        required_terms=("FastAPI", "PostgreSQL"),
        expected_statuses=(("FastAPI", "partial"), ("PostgreSQL", "matched")),
        vacancy=(
            "Ищем Backend-разработчика Python. Обязательно: проектирование HTTP API "
            "на FastAPI и работа с PostgreSQL. Опыт в платёжном домене будет плюсом."
        ),
        facts=(
            "В транспортной команде разработал HTTP API для отслеживания поставок на FastAPI.",
            "Хранил историю поставок в PostgreSQL и добавил индексы для поиска по маршрутам.",
        ),
        expected=(
            "Выделить HTTP API, FastAPI и PostgreSQL на примере поставок. "
            "Платёжный опыт отсутствует в предоставленных фактах."
        ),
    ),
    VacancyCase(
        key="production-ai",
        required_terms=("document search", "multi-agent", "Python"),
        expected_statuses=(("document search", "matched"), ("Python", "matched")),
        vacancy=(
            "We need an AI Engineer who has implemented retrieval for document search "
            "and operated multi-agent workflows in production. Scripting in Python is required."
        ),
        facts=(
            "[production] В продуктовой команде разработал поиск по внутренним документам на Python и Qdrant.",
            "[learning] В учебном проекте собрал взаимодействие двух агентов через A2A.",
        ),
        expected=(
            "Highlight Python and production document retrieval. Present A2A only as a learning "
            "project. Production multi-agent operation remains unverified."
        ),
    ),
)
