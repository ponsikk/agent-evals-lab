"""Two blind first-pass assessments followed by one bounded peer-check round."""

import os
from functools import partial
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import activity
from .models import model_actor, structured


class Assessment(BaseModel):
    summary: str = Field(
        min_length=1,
        description="Кратко укажи, какие исходные факты проверены и что осталось неопределённым.",
    )
    issues: list[str] = Field(
        max_length=12,
        description="Конкретные дефекты с указанием требования, строки сметы или свидетельства.",
    )


class Vote(BaseModel):
    number: int = Field(ge=1)
    verdict: Literal["confirm", "dispute"]
    reason: str = Field(min_length=1)

    kind: Literal["defect", "question", "external"] = "external"
    evidence: str = Field(default="", max_length=320)
    headline: str = Field(default="", max_length=140)


class PeerReview(BaseModel):
    votes: list[Vote]


class Panel(TypedDict, total=False):
    mode: str
    run_id: str
    stage: str
    artifact: dict
    primary: dict
    secondary: dict
    primary_votes: list[dict]
    secondary_votes: list[dict]
    issues: list[str]
    decision: str
    findings: list[dict]


ROLES = {"primary": "REVIEWER", "secondary": "SECOND_REVIEWER"}
PEER = {"primary": "secondary", "secondary": "primary"}
RUBRIC = (
    "Проверь ТЗ по брифу: полнота, проверяемость приёмки, выдуманные условия. "
    "Если дана смета, сопоставь трудоёмкость и AI-экономию с составом работ и содержанием аналогов. "
    "Число найденных карточек и похожие слова сами по себе не обосновывают часы. "
    "Различай конкретный дефект и открытый вопрос. В summary назови проверенное свидетельство, "
    "в том числе при нуле замечаний. Каждое замечание привяжи к тексту брифа, ключу требования "
    "или строке сметы. Не придумывай ошибки для заполнения списка."
)


async def assess(state, slot):
    demo = state["mode"] == "demo"
    role = ROLES[slot]
    model = ("Демо · " + role) if demo else os.getenv(role + "_MODEL")
    if not model and slot == "secondary":
        return {slot: {}}
    activity.emit(
        state["run_id"],
        model if demo else model_actor(role),
        state["stage"] + " · независимое чтение, результат по схеме Assessment",
    )
    if demo:
        keys = [r["key"] for r in state["artifact"]["spec"]["requirements"]]
        if slot == "primary" and "retry" not in keys:
            result = Assessment(
                summary="У клиента возможна потеря ответа; критерия приёмки повтора нет.",
                issues=["Пропущен повтор запроса после потери ответа."],
            )
        else:
            result = Assessment(
                summary="Проверены критерии для " + ", ".join(keys) + ".", issues=[]
            )
    else:
        try:
            result = await structured(role, Assessment, RUBRIC, state["artifact"])
        except Exception:
            activity.emit(state["run_id"], model, "Независимая проверка не выполнена")
            raise
    activity.emit(
        state["run_id"],
        model,
        f"Замечаний: {len(result.issues)} · {result.summary}",
        details=result.model_dump(),
    )
    return {slot: dict(model=model, **result.model_dump())}


async def peer_check(state, slot):
    target = state[PEER[slot]]
    reviewer = state[slot]
    if not reviewer or not target or not target["issues"]:
        return {slot + "_votes": []}
    activity.emit(
        state["run_id"],
        reviewer["model"] if state["mode"] == "demo" else model_actor(ROLES[slot]),
        "Перекрёстная проверка · оцениваем замечания коллеги по брифу и документу",
    )
    if state["mode"] == "demo":
        votes = [
            Vote(
                number=i,
                verdict="confirm",
                reason="Отдельный критерий повтора действительно отсутствует.",
                kind="defect",
                evidence="Повтор запроса после потери ответа возвращает прежнюю бронь.",
                headline="Добавить приёмку повторного запроса",
            )
            for i in range(1, len(target["issues"]) + 1)
        ]
    else:
        numbered = [
            {"number": i, "finding": text} for i, text in enumerate(target["issues"], 1)
        ]
        try:
            result = await structured(
                ROLES[slot],
                PeerReview,
                "Перепроверь каждое пронумерованное замечание коллеги по брифу и артефакту. "
                "На каждый номер дай ровно одно решение confirm или dispute и краткое проверяемое основание. "
                "Если доказательств недостаточно, выбери dispute и поясни, чего не хватает. В kind укажи defect для конкретной ошибки, question для решения заказчика, external для гипотезы, требующей внешней проверки. В evidence скопируй дословно 12–320 символов из брифа, требования, вопроса или основания строки сметы, иначе оставь пустым. В headline кратко назови предмет замечания.",
                {"artifact": state["artifact"], "findings": numbered},
            )
            votes = result.votes
            if sorted(v.number for v in votes) != list(range(1, len(numbered) + 1)):
                raise ValueError("Ответ ревьюера не покрывает номера замечаний")
        except Exception:
            activity.emit(
                state["run_id"], reviewer["model"], "Перекрёстная проверка не выполнена"
            )
            raise
    checked = [v.model_dump() for v in votes]
    activity.emit(
        state["run_id"],
        reviewer["model"],
        "Получены решения по замечаниям",
        details=checked,
    )
    return {slot + "_votes": checked}


def reconcile(state):
    findings = []
    actions = []
    for slot, other in PEER.items():
        if not state[slot]:
            continue
        votes = {v["number"]: v for v in state[other + "_votes"]}
        for i, issue in enumerate(state[slot]["issues"], 1):
            vote = votes.get(i)
            status = vote["verdict"] if vote else "single"
            findings.append(
                {
                    "author": state[slot]["model"],
                    "issue": issue,
                    "verdict": status,
                    "peer": state[other].get("model"),
                    "reason": vote["reason"] if vote else "",
                    **{
                        k: vote[k] if vote else ""
                        for k in ("kind", "evidence", "headline")
                    },
                }
            )
            if status == "dispute":
                actions.append(
                    "Перепроверь спорное замечание по исходным данным: "
                    + issue
                    + " Возражение: "
                    + vote["reason"]
                )
            else:
                actions.append(issue)
    if not state["secondary"]:
        decision = "Проверка одним ревьюером"
    elif not findings:
        decision = "Оба ревьюера не указали дефектов"
    elif any(f["verdict"] == "dispute" for f in findings):
        decision = "Есть разногласия"
    else:
        decision = "Замечания подтверждены перекрёстно"
    return {
        "issues": list(dict.fromkeys(actions)),
        "findings": findings,
        "decision": decision,
    }


def build_panel():
    graph = StateGraph(Panel)
    for slot in ROLES:
        graph.add_node(slot, partial(assess, slot=slot))
        graph.add_edge(START, slot)
    for slot in ROLES:
        graph.add_node(slot + "_check", partial(peer_check, slot=slot))
        graph.add_edge(list(ROLES), slot + "_check")
    graph.add_node("reconcile", reconcile)
    graph.add_edge(["primary_check", "secondary_check"], "reconcile")
    graph.add_edge("reconcile", END)
    return graph.compile()


panel = build_panel()
