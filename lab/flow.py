import os
from typing import TypedDict
from uuid import uuid4

import httpx
from langgraph.graph import END, START, StateGraph

from . import activity
from .domain import CATALOG, Requirement, Specification, demo_keys
from .finding_eval import evaluate_findings
from .models import model_actor, structured
from .review import panel


class State(TypedDict, total=False):
    parent_spec: dict | None
    brief: str
    mode: str
    policy: str
    spec: dict
    estimate: dict
    history: list[dict]
    issues: list[str]
    repaired: bool
    run_id: str


def event(s, stage, **details):
    return [*s.get("history", []), {"stage": stage, **details}]


async def draft(s):
    activity.emit(
        s["run_id"],
        "LangGraph",
        "Узел draft · одна доработка"
        if s.get("issues")
        else "Узел draft · начинаем с ТЗ",
    )
    activity.emit(
        s["run_id"],
        model_actor("WRITER") if s["mode"] == "live" else "Демо · сценарный автор",
        "Исправляем ТЗ по замечаниям"
        if s.get("issues")
        else "Готовим требования и критерии приёмки",
    )
    if s["mode"] == "demo":
        keys = demo_keys(s["brief"])
        # Deliberate fixture defect: the scripted writer overlooks retries until reviewed.
        if not s.get("issues"):
            keys.remove("retry")
        spec = Specification(
            title="Сервис бронирования переговорок",
            questions=["Кто может отменить бронь?"],
            requirements=[
                Requirement(key=k, title=CATALOG[k][0], acceptance=CATALOG[k][3])
                for k in keys
            ],
        )
    else:
        spec = await structured(
            "WRITER",
            Specification,
            "Ты системный аналитик. Заказчик описывает идею своими словами, иногда в одном предложении. Составь предварительное ТЗ даже при неполных данных. Уточнения о продукте вынеси в открытые вопросы, проектные допущения явно обозначь. Ставку и метод расчёта определяет сервис сметы. У каждого требования уникальный стабильный key, заголовок и проверяемый критерий приёмки. Приводи открытые вопросы, сохрани действующие требования и учти замечания.",
            {
                "brief": s["brief"],
                "previous": s.get("spec") or s.get("parent_spec"),
                "review": s.get("issues", []),
            },
        )
    activity.emit(
        s["run_id"],
        "Pydantic",
        f"ТЗ соответствует схеме · требований: {len(spec.requirements)}",
    )
    keys = [r.key for r in spec.requirements]
    if len(keys) != len(set(keys)):
        raise ValueError("Автор вернул повторяющиеся ключи требований.")
    return {
        "spec": spec.model_dump(),
        "repaired": bool(s.get("issues")) or s.get("repaired", False),
        "history": event(s, "ТЗ", requirements=keys),
    }


async def review(s, stage):
    artifact = {
        "brief": s["brief"],
        "spec": s["spec"],
        "estimate": s.get("estimate") if stage == "Проверка сметы и ТЗ" else None,
    }
    activity.emit(
        s["run_id"],
        "LangGraph",
        stage
        + " · запускаем независимые ветви ревью и ждём их перед перекрёстной проверкой",
    )
    result = await panel.ainvoke(
        {
            "mode": s["mode"],
            "run_id": s["run_id"],
            "stage": stage,
            "artifact": artifact,
        }
    )
    evaluated = evaluate_findings(result["findings"], artifact)
    activity.emit(
        s["run_id"],
        "Eval · Python",
        f"Сверили цитаты с документом · с опорой на текст: {evaluated['counts']['grounded']}, уточнений: {evaluated['counts']['clarify']}, на ручную проверку: {evaluated['counts']['manual']}",
    )
    assessments = [result[key] for key in ("primary", "secondary") if result[key]]
    activity.emit(s["run_id"], "LangGraph", result["decision"])
    if result["issues"] and not s.get("repaired"):
        route = "Возвращаем замечания автору на единственную доработку"
    elif stage == "Проверка ТЗ":
        route = "Передаём ТЗ сметчику"
    elif result["issues"]:
        route = "Доработка уже использована · сохраняем оставшиеся замечания"
    else:
        route = "Финальное ревью завершено · переходим к итоговым проверкам"
    activity.emit(s["run_id"], "LangGraph", route)
    return {
        "issues": result["issues"],
        "history": event(
            s,
            stage,
            issues=result["issues"],
            assessments=assessments,
            review_eval=evaluated,
            findings=result["findings"],
            decision=result["decision"],
        ),
    }


async def inspect_spec(s):
    return await review(s, "Проверка ТЗ")


async def inspect_final(s):
    return await review(s, "Проверка сметы и ТЗ")


async def price(s):
    activity.emit(
        s["run_id"],
        "A2A",
        "Читаем Agent Card и отправляем ТЗ сметчику через JSON-RPC message/send",
    )
    host = os.environ.get("ESTIMATOR_URL", "http://localhost:8001")
    async with httpx.AsyncClient(timeout=300) as client:
        card = await client.get(host + "/.well-known/agent-card.json")
        card.raise_for_status()
        message = {
            "kind": "message",
            "role": "user",
            "contextId": s["run_id"],
            "messageId": str(uuid4()),
            "parts": [{"kind": "data", "data": {"spec": s["spec"], "mode": s["mode"]}}],
        }
        result = await client.post(
            card.json()["url"],
            json={
                "jsonrpc": "2.0",
                "id": str(uuid4()),
                "method": "message/send",
                "params": {"message": message},
            },
        )
        result.raise_for_status()
        body = result.json()
        if "error" in body:
            raise ValueError(body["error"]["message"])
        task = body["result"]
        if task["status"]["state"] != "completed" or task["contextId"] != s["run_id"]:
            raise ValueError("Ответ сметчика не соответствует запуску.")
        estimate = task["artifacts"][0]["parts"][0]["data"]
        activity.emit(
            s["run_id"],
            "A2A · Task / Artifact",
            f"Смета получена · {estimate['assisted_rub']} ₽ с AI",
        )
    return {
        "estimate": estimate,
        "history": event(
            s,
            "Расчёт сметы",
            task=task["id"],
            total=estimate["assisted_rub"],
            tools=[{"name": t["tool"], "query": t["query"]} for t in estimate["tools"]],
        ),
    }


def graph():
    g = StateGraph(State)
    for fn in (draft, inspect_spec, price, inspect_final):
        g.add_node(fn.__name__, fn)
    g.add_edge(START, "draft")
    g.add_conditional_edges(
        "draft",
        lambda s: (
            "inspect_spec"
            if s["policy"] == "staged" and not s.get("repaired")
            else "price"
        ),
    )
    g.add_conditional_edges(
        "inspect_spec", lambda s: "draft" if s["issues"] else "price"
    )
    g.add_conditional_edges(
        "price", lambda s: END if s["policy"] == "baseline" else "inspect_final"
    )
    g.add_conditional_edges(
        "inspect_final",
        lambda s: "draft" if s["issues"] and not s.get("repaired") else END,
    )
    return g.compile()


workflow = graph()
