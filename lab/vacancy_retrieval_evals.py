"""Compare the vacancy retrievers against fixed evidence references."""

import os
from contextlib import closing
from statistics import fmean

from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel, ConfigDict, Field, model_validator
from qdrant_client import QdrantClient

from .vacancy_retrieval import SearchMode, SearchSettings, rank_evidence

MODES = ("hash", "hybrid")
MODE_NAMES = {"hash": "hash", "hybrid": "hybrid + rerank"}


class RetrievalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1)
    query: str = Field(min_length=1)
    facts: dict[str, str]
    gold_fact_ids: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_gold(self):
        gold = set(self.gold_fact_ids)
        if not gold <= self.facts.keys() or len(gold) != len(self.gold_fact_ids):
            raise ValueError("Эталон должен содержать уникальные ID из профиля.")
        return self


RETRIEVAL_CASES = (
    RetrievalCase(
        key="backend-api",
        query="Опыт разработки HTTP API на FastAPI и хранения данных в PostgreSQL",
        facts={
            "F1": "Анализировал конверсию мобильного приложения.",
            "F2": "Разработал HTTP API для выдачи статусов перевозок на FastAPI.",
            "F3": "Обновил сценарии автоматизированных тестов Android.",
            "F4": "Хранил историю маршрутов в PostgreSQL и создал индексы по номеру отправления.",
            "F5": "Проектировал экраны для администраторов в Figma.",
            "F6": "Выполнял разовую миграцию аналитики из CSV в ClickHouse.",
        },
        gold_fact_ids=("F2", "F4"),
    ),
    RetrievalCase(
        key="production-ai",
        query="Implemented document search over internal user manuals and verified result relevance.",
        facts={
            "F1": "Поддерживал интерфейс административной панели.",
            "F2": "В рабочем сервисе реализовал поиск по внутренним руководствам для пользователей.",
            "F3": "Создавал отчёты о поисковых запросах рекламного сайта.",
            "F4": "Вручную разметил релевантность найденных инструкций и проверял выдачу на контрольных запросах.",
            "F5": "Подготовил инструкцию по подключению к VPN.",
            "F6": "В учебном проекте собрал чат двух агентов.",
        },
        gold_fact_ids=("F2", "F4"),
    ),
    RetrievalCase(
        key="tech-lead-nodejs",
        query="Commercial development with TypeScript and deployment with Docker and Kubernetes.",
        facts={
            "F1": "Разработал персональный сайт на JavaScript.",
            "F2": "Использовал Docker и Kubernetes для развёртывания сервисов.",
            "F3": "Вёл расписание дежурств отдела поддержки.",
            "F4": "Два года разрабатывал интерфейсы на TypeScript в коммерческом проекте.",
            "F5": "Собрал прототип API на Java.",
            "F6": "Настроил обработку очереди RabbitMQ.",
        },
        gold_fact_ids=("F2", "F4"),
    ),
)


class MetricResult(BaseModel):
    score: float | None = Field(default=None, ge=0, le=1)
    error: str | None = None


class RetrievalRun(BaseModel):
    case: str
    mode: SearchMode
    fact_ids: list[str] = Field(default_factory=list)
    precision: MetricResult = Field(default_factory=MetricResult)
    recall: MetricResult = Field(default_factory=MetricResult)
    retrieval_error: str | None = None

    @property
    def complete(self) -> bool:
        return self.precision.score is not None and self.recall.score is not None


def measure(metric, test_case):
    try:
        return MetricResult(score=float(metric.measure(test_case)))
    except Exception as exc:
        return MetricResult(error=type(exc).__name__)


def compare(judge, cases=None) -> list[RetrievalRun]:
    rows = []
    cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or None
    metric_options = {
        "model": judge, "threshold": None, "include_reason": False,
        "async_mode": False, "eval_mode": "llm",
    }
    for case in RETRIEVAL_CASES if cases is None else cases:
        expected = "\n".join(case.facts[key] for key in case.gold_fact_ids)
        with closing(QdrantClient(":memory:")) as db:
            for mode in MODES:
                try:
                    (path,) = rank_evidence(
                        case.facts, [case.query], settings=SearchSettings(mode=mode, cache_dir=cache_dir),
                        qdrant=db,
                    )
                    found = [case.facts[key] for key in path.fused]
                except Exception as exc:
                    rows.append(RetrievalRun(case=case.key, mode=mode, retrieval_error=type(exc).__name__))
                    continue

                if found:
                    test_case = LLMTestCase(
                        name=f"{case.key}/{mode}", input=case.query,
                        expected_output=expected, retrieval_context=found,
                    )
                    precision = measure(ContextualPrecisionMetric(**metric_options), test_case)
                    recall = measure(ContextualRecallMetric(**metric_options), test_case)
                else:
                    precision = recall = MetricResult(score=0)
                rows.append(RetrievalRun(
                    case=case.key, mode=mode, fact_ids=path.fused, precision=precision, recall=recall,
                ))
    return rows


def score_text(score):
    return "—" if score is None else f"{score:.3f}"


def average(runs, metric):
    scores = [getattr(row, metric).score for row in runs]
    return fmean(scores) if scores and all(score is not None for score in scores) else None


def render_table(rows):
    summary = {}
    lines = [
        "| Режим | Contextual Precision | Contextual Recall |",
        "| --- | ---: | ---: |",
    ]
    for mode, label in MODE_NAMES.items():
        runs = [row for row in rows if row.mode == mode]
        scores = tuple(average(runs, metric) for metric in ("precision", "recall"))
        summary[mode] = scores
        lines.append(f"| {label} | {score_text(scores[0])} | {score_text(scores[1])} |")
    delta = [
        f"{hybrid - baseline:+.3f}" if baseline is not None and hybrid is not None else "—"
        for baseline, hybrid in zip(summary["hash"], summary["hybrid"], strict=True)
    ]
    lines.extend([
        f"| Дельта hybrid − hash | {delta[0]} | {delta[1]} |",
        "",
        "| Кейс | Режим | Precision | Recall | ID в порядке выдачи | Ошибка |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ])
    for row in rows:
        errors = ", ".join(filter(None, (
            f"Поиск {row.retrieval_error}" if row.retrieval_error else None,
            f"Precision {row.precision.error}" if row.precision.error else None,
            f"Recall {row.recall.error}" if row.recall.error else None,
        )))
        ids = ", ".join(row.fact_ids) or "—"
        lines.append(
            f"| {row.case} | {MODE_NAMES[row.mode]} | {score_text(row.precision.score)} | "
            f"{score_text(row.recall.score)} | {ids} | {errors or '—'} |"
        )
    return "\n".join(lines)
