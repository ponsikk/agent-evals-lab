import os
from typing import TypedDict
from uuid import uuid4

import httpx
from langgraph.graph import END, START, StateGraph

from .domain import CATALOG, Requirement, Review, Specification, demo_keys
from .models import structured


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
            "Ты системный аналитик. Сформируй техническое задание. У каждого требования уникальный стабильный key, заголовок и проверяемый критерий приёмки. Приводи открытые вопросы, сохрани действующие требования и учти замечания.",
            {
                "brief": s["brief"],
                "previous": s.get("spec") or s.get("parent_spec"),
                "review": s.get("issues", []),
            },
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
    if s["mode"] == "demo":
        issues = (
            []
            if any(r["key"] == "retry" for r in s["spec"]["requirements"])
            else ["Пропущен повтор запроса после потери ответа."]
        )
    else:
        result = await structured(
            "REVIEWER",
            Review,
            "Проверь результат по исходному брифу. Указывай конкретные пропуски, противоречия или необоснованные сметные допущения со ссылкой на требование. issues пуст, если замечаний нет.",
            {
                "brief": s["brief"],
                "spec": s["spec"],
                "estimate": s.get("estimate")
                if stage == "Проверка сметы и ТЗ"
                else None,
            },
        )
        issues = result.issues
    return {"issues": issues, "history": event(s, stage, issues=issues)}


async def inspect_spec(s):
    return await review(s, "Проверка ТЗ")


async def inspect_final(s):
    return await review(s, "Проверка сметы и ТЗ")


async def price(s):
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
    return {
        "estimate": estimate,
        "history": event(
            s, "Расчёт сметы", task=task["id"], total=estimate["assisted_rub"]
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
