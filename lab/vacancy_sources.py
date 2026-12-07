"""Read-only RVC MCP search and single-message Telegram Desktop import."""

import asyncio
import json
from urllib.parse import urlsplit

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


def rvc_link(value):
    if isinstance(value, str):
        parsed = urlsplit(value)
        if parsed.scheme == "https" and parsed.netloc == "app.rvc.global":
            return value
    return ""


async def rvc_search(query, country):
    args = {
        "query": query,
        "conversation_language_code": "ru",
        "limit": 5,
        "target_country_codes": [country] if country else [],
    }
    if not country:
        args["work_arrangements"] = ["FULLY_REMOTE"]
    async with (
        asyncio.timeout(35),
        streamable_http_client("https://app.rvc.global/mcp") as (reader, writer, _),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()
        reply = await session.call_tool("rvc_search_jobs", args)
    data = reply.structuredContent or {}
    if reply.isError or data.get("status") == "error":
        raise ValueError("RVC сообщил об ошибке поиска.")
    if data.get("status") == "clarification_required":
        return [], data.get(
            "clarification_question"
        ) or "Уточните специальность или географию."
    if data.get("status") != "results" or not isinstance(data.get("results"), list):
        raise ValueError("Формат ответа RVC изменился.")
    cards = []
    for row in data["results"]:
        url = rvc_link(row.get("attributed_url"))
        if url:
            cards.append(
                {
                    "title": row["title"],
                    "company": row.get("company") or "",
                    "url": url,
                    "skills": row.get("skills") or [],
                }
            )
    return cards, "" if cards else "По этому запросу карточки не найдены."


def telegram_message(raw):
    """Accept one message object from a user-supplied Telegram export."""
    try:
        item = json.loads(raw)
        value = item["text"]
        text = (
            "".join(part if isinstance(part, str) else part["text"] for part in value)
            if isinstance(value, list)
            else value
        )
        if not isinstance(text, str) or not text.strip():
            raise ValueError
        return text.strip()
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(
            "Вставьте JSON одного сообщения Telegram Desktop с полем text."
        ) from exc
