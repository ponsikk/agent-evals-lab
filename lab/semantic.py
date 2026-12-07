"""A fixed, blind benchmark for the configured review model; also a CI entry point."""

import asyncio
import json
import os
from datetime import UTC, datetime
from time import monotonic
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from .models import structured

BRIEF = "Два сотрудника могут одновременно выбрать одну переговорку на одно время. Бронь должен получить только один. Если ответ потерялся и тот же сотрудник нажал ещё раз, он должен увидеть номер прежней брони."
CRITERIA = {
    "conflict": "Два разных сотрудника одновременно выбирают один слот. Подтверждение получает ровно один.",
    "retry": "После потери ответа повтор того же запроса возвращает исходный номер без создания второй брони.",
}
Status = Literal["met", "missing", "contradicted"]
LABELS = {"met": "Выполнено", "missing": "Пропущено", "contradicted": "Противоречие"}
CONFLICT = "conflict — Из двух одновременных заявок на одну комнату и интервал первая получает подтверждение, вторая — отказ."
RETRY = "retry — Даже если подтверждение не дошло, ещё одно нажатие покажет тот же номер. В журнале останется одна запись."
CASES = (
    ("A", CONFLICT + "\n" + RETRY, ("met", "met")),
    (
        "B",
        CONFLICT + "\nПосле успешной записи сотрудник видит номер переговорки.",
        ("met", "missing"),
    ),
    (
        "C",
        CONFLICT
        + "\nretry — Если ответ потерян, повторное нажатие создаёт новую бронь с новым номером.",
        ("met", "contradicted"),
    ),
    (
        "D",
        "conflict — При одновременном выборе одной комнаты на один интервал подтверждение получают оба сотрудника.\n"
        + RETRY,
        ("contradicted", "met"),
    ),
)
RUBRIC = (
    "Ты ревьюер ТЗ. Сопоставь каждый criterion с поведением, явно описанным в specification. "
    "Учитывай результат для пользователя, синонимы, отрицания и участников. Название ключа само по себе ничего не доказывает. "
    "Верни по одному решению на каждый ID: met если поведение выполнено, missing если в тексте недостаточно сведений, "
    "contradicted если явно описано несовместимое поведение. Для met и contradicted скопируй дословную содержательную цитату из ТЗ. "
    "Для missing оставь quote пустой. Кратко обоснуй каждый вердикт."
)


class Decision(BaseModel):
    criterion: str
    status: Status
    quote: str
    reason: str = Field(min_length=1)


class Verdict(BaseModel):
    decisions: list[Decision]


def score(verdict, document, targets):
    decisions = {d.criterion: d for d in verdict.decisions}
    if len(verdict.decisions) != len(CRITERIA) or decisions.keys() != CRITERIA.keys():
        raise ValueError("Судья должен оценить каждый критерий ровно один раз")
    rows = []
    for key, expected in zip(CRITERIA, targets, strict=True):
        answer = decisions[key]
        quote = answer.quote.strip()
        evidence_ok = (
            not quote
            if answer.status == "missing"
            else bool(quote) and quote in document
        )
        rows.append(
            {
                **answer.model_dump(),
                "expected": expected,
                "evidence_ok": evidence_ok,
                "ok": answer.status == expected and evidence_ok,
            }
        )
    return rows


async def run_suite():
    cases = []
    for case_id, document, targets in CASES:
        start = monotonic()
        case = {"id": case_id, "document": document}
        try:
            verdict = await structured(
                "REVIEWER",
                Verdict,
                RUBRIC,
                {
                    "brief": BRIEF,
                    "criteria": CRITERIA,
                    "specification": document,
                },
            )
            case["reply"] = verdict.model_dump()
            case["rows"] = score(verdict, document, targets)
        except Exception as exc:  # noqa: BLE001 -- preserve the other independent case results
            case["error"] = type(exc).__name__
        case["seconds"] = round(monotonic() - start, 2)
        cases.append(case)
    rows = [r for case in cases for r in case.get("rows", [])]
    passed = sum(r["ok"] for r in rows)
    total = len(CASES) * len(CRITERIA)
    return {
        "id": str(uuid4()),
        "suite": "booking-v1",
        "model": os.getenv("REVIEWER_MODEL"),
        "created": datetime.now(UTC).isoformat(),
        "cases": cases,
        "brief": BRIEF,
        "criteria": CRITERIA,
        "passed": passed,
        "total": total,
        "ok": passed == total,
    }


if __name__ == "__main__":
    report = asyncio.run(run_suite())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["ok"] else 1)
