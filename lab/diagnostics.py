"""Run inside the estimator: python -m lab.diagnostics [models]."""

import argparse
import asyncio
import json
import os
import sys
from contextlib import closing
from uuid import uuid4

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .domain import CATALOG
from .knowledge import COLLECTION, client


async def local():
    with closing(client()) as db:
        count = db.count(COLLECTION, exact=True).count
    if not count:
        raise RuntimeError("Коллекция аналогов пуста.")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "lab.mcp_server"],
        env={"QDRANT_URL": os.environ["QDRANT_URL"]},
    )
    async with (
        stdio_client(params) as (reader, writer),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()
        names = [t.name for t in (await session.list_tools()).tools]
        result = await session.call_tool(
            "search_similar_work", {"query": CATALOG["retry"][0]}
        )
        if result.isError:
            raise RuntimeError("MCP search_similar_work завершился с ошибкой.")
        hits = json.loads(result.content[0].text)
    if not any(hit["id"] == "retry" for hit in hits):
        raise RuntimeError("В выдаче отсутствует ожидаемый учебный аналог retry.")
    title, _, _, acceptance = CATALOG["retry"]
    data = {
        "mode": "demo",
        "spec": {
            "title": "Проверка повтора",
            "requirements": [
                {"key": "retry", "title": title, "acceptance": acceptance}
            ],
            "questions": [],
        },
    }
    async with httpx.AsyncClient(timeout=60) as http:
        card = await http.get("http://localhost:8001/.well-known/agent-card.json")
        card.raise_for_status()
        agent = card.json()
        response = await http.post(
            agent["url"],
            json={
                "jsonrpc": "2.0",
                "id": "probe",
                "method": "message/send",
                "params": {
                    "message": {
                        "kind": "message",
                        "messageId": str(uuid4()),
                        "role": "user",
                        "parts": [{"kind": "data", "data": data}],
                    }
                },
            },
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("error"):
            raise RuntimeError(str(payload["error"]))
        task = payload["result"]
    artifact = task["artifacts"][0]
    total = artifact["parts"][0]["data"]["assisted_rub"]
    if task["status"]["state"] != "completed" or total != 3000:
        raise RuntimeError("Неожиданная смета от агента.")
    print(
        json.dumps(
            {
                "qdrant": {"collection": COLLECTION, "points": count},
                "mcp": {"tools": names, "hits": hits},
                "a2a": {
                    "version": agent["protocolVersion"],
                    "task": task["id"],
                    "state": "completed",
                    "artifact": artifact["name"],
                    "assisted_rub": total,
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


async def models():
    base = os.getenv("MODEL_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    async with httpx.AsyncClient(timeout=20) as http:
        response = await http.get(base + "/models")
        response.raise_for_status()
    ids = sorted(
        m["id"]
        for m in response.json()["data"]
        if m["id"].startswith(("qwen/", "google/gemini"))
        and "tools" in m.get("supported_parameters", [])
    )
    print(
        "\n".join(ids)
        or "Нет моделей Qwen/Gemini с признаком tools в публичном каталоге."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target", choices=["local", "models"], default="local", nargs="?"
    )
    try:
        asyncio.run(models() if parser.parse_args().target == "models" else local())
    except httpx.HTTPStatusError as exc:
        sys.exit(
            f"HTTP {exc.response.status_code} от {exc.request.url.host}. Запрос на генерацию не выполнялся."
        )
