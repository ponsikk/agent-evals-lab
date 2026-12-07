import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

from . import activity
from .domain import Budget, Mode, Specification, Work
from .knowledge import seed
from .models import chat, model_actor, structured


class EstimateInput(BaseModel):
    spec: Specification
    mode: Mode
    corrections: list[str] = Field(default_factory=list)
    demo_omit_row: bool = False


@asynccontextmanager
async def lifespan(app):
    activity.init()
    for attempt in range(30):
        try:
            await asyncio.to_thread(seed)
            break
        except Exception:
            if attempt == 29:
                raise
            await asyncio.sleep(1)
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/.well-known/agent-card.json")
def card(request: Request):
    return {
        "protocolVersion": "0.3.0",
        "name": "Сметчик",
        "description": "Оценка работ по спецификации",
        "url": str(request.base_url) + "a2a",
        "version": "1.0.0",
        "preferredTransport": "JSONRPC",
        "capabilities": {"streaming": False},
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json"],
        "skills": [
            {
                "id": "estimate",
                "name": "Смета",
                "description": "Оценить трудозатраты проекта",
                "tags": ["estimate"],
            }
        ],
    }


async def estimate(data: EstimateInput, context_id: str | None = None):
    activity.emit(
        context_id,
        "MCP",
        "Сметчик запускает локальный сервер инструментов и открывает сессию по stdio",
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "lab.mcp_server"],
        env={"QDRANT_URL": os.environ["QDRANT_URL"]},
    )
    events = []
    async with (
        stdio_client(params) as (reader, writer),
        ClientSession(reader, writer) as mcp,
    ):
        await mcp.initialize()

        async def call(name, args):
            detail = args.get("query")
            descriptions = {
                "get_rate_card": "читаем ставку",
                "calculate_estimate": "считаем рубли по часам и ставке",
                "search_similar_work": "ищем аналоги",
            }
            activity.emit(
                context_id,
                "MCP",
                f"{name} · {descriptions[name]}" + (f" · {detail}" if detail else ""),
            )
            result = await mcp.call_tool(name, args)
            if result.isError:
                raise ValueError(f"Ошибка инструмента {name}")
            value = json.loads(result.content[0].text)
            if name == "search_similar_work":
                activity.emit(
                    context_id,
                    "Qdrant",
                    f"Поиск вернул аналогов: {len(value)}",
                    details=value,
                )
            if name != "search_similar_work":
                activity.emit(context_id, "MCP", name + " · результат", details=value)
            events.append({"tool": name, "query": args.get("query"), "output": value})
            return value

        await call("get_rate_card", {})
        if data.mode == "demo":
            rows = []
            for req in data.spec.requirements:
                hits = await call(
                    "search_similar_work", {"query": req.title, "domain": "booking"}
                )
                ref = next((item for item in hits if item["id"] == req.key), None)
                if ref is None:
                    raise ValueError(f"Не найден учебный аналог {req.key}")
                rows.append(
                    Work(
                        key=req.key,
                        title=req.title,
                        manual=ref["manual"],
                        assisted=ref["assisted"],
                        basis=f"Учебный аналог {ref['id']}",
                    )
                )
            if data.demo_omit_row and len(rows) > 1:
                activity.emit(
                    context_id,
                    "Демо",
                    "Учебный дефект · сметчик пропускает последнюю строку",
                )
                rows.pop()
            budget = Budget(rows=rows)
        else:
            tools = await mcp.list_tools()
            search_tool = next(
                t for t in tools.tools if t.name == "search_similar_work"
            )
            choices = chat("WRITER").bind_tools(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": search_tool.name,
                            "description": search_tool.description,
                            "parameters": search_tool.inputSchema,
                        },
                    }
                ]
            )
            activity.emit(
                context_id,
                model_actor("WRITER"),
                "Tool calling · модель выбирает запросы к инструменту поиска",
            )
            response = await choices.ainvoke(
                [
                    (
                        "system",
                        "Подбери до пяти поисковых запросов на русском для оценки работ. Используй доступный инструмент, если аналоги помогут.",
                    ),
                    ("human", data.spec.model_dump_json()),
                ]
            )
            activity.emit(
                context_id,
                model_actor("WRITER"),
                "Предложенные вызовы инструментов",
                details=response.tool_calls,
            )
            for choice in response.tool_calls[:5]:
                if choice["name"] == search_tool.name:
                    await call(choice["name"], choice["args"])
            activity.emit(
                context_id,
                model_actor("WRITER"),
                "Оцениваем часы вручную и с AI по требованиям и результатам поиска · схема Budget",
            )
            budget = await structured(
                "WRITER",
                Budget,
                "По каждому требованию оцени два сценария с одинаковыми критериями приёмки: manual — часы работы человека вручную, assisted — часы участия человека при работе с AI, включая проверку результата. Покажи предположения и причину различия часов. Ставку предоставляет get_rate_card, итог в рублях рассчитывает calculate_estimate. Для каждого требования одна строка со своим key. В basis приведи основание и допущение об AI. Аналоги синтетические.",
                {
                    "spec": data.spec.model_dump(),
                    "sources": events,
                    "corrections": data.corrections,
                },
            )
        activity.emit(
            context_id,
            "Сметчик",
            "Получены часы по строкам",
            details=budget.model_dump(),
        )
        totals = await call("calculate_estimate", {"budget": budget.model_dump()})
    return dict(totals, tools=events)


async def wait_for_disconnect(request: Request):
    while (await request.receive())["type"] != "http.disconnect":
        pass


@app.post("/a2a")
async def rpc(request: Request):
    body = await request.json()
    rpc_id = body.get("id")

    def error(code, message):
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": code, "message": message},
        }

    if body.get("method") != "message/send":
        return error(-32601, "Method not supported")
    try:
        message = body["params"]["message"]
        data = EstimateInput.model_validate(message["parts"][0]["data"])
    except (KeyError, IndexError, TypeError, ValueError):
        return error(-32602, "Invalid estimate input")
    operation = asyncio.create_task(estimate(data, message.get("contextId")))
    disconnect = asyncio.create_task(wait_for_disconnect(request))
    try:
        done, _ = await asyncio.wait(
            {operation, disconnect}, return_when=asyncio.FIRST_COMPLETED
        )
        if operation not in done:
            return Response(status_code=499)
        result = operation.result()
    except Exception as exc:  # noqa: BLE001 -- convert service failures to JSON-RPC errors
        return error(-32603, f"Ошибка расчёта ({type(exc).__name__})")
    finally:
        for task in (operation, disconnect):
            if not task.done():
                task.cancel()
        await asyncio.gather(operation, disconnect, return_exceptions=True)
    artifact = {
        "artifactId": str(uuid4()),
        "name": "estimate",
        "parts": [{"kind": "data", "data": result}],
    }
    return {
        "jsonrpc": "2.0",
        "id": rpc_id,
        "result": {
            "kind": "task",
            "id": str(uuid4()),
            "contextId": message.get("contextId") or str(uuid4()),
            "status": {"state": "completed"},
            "artifacts": [artifact],
        },
    }
