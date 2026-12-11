"""Call the local evidence tools over MCP stdio."""

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from itertools import batched

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from . import vacancy_activity as trace
from .vacancy_retrieval import MCP_QUERY_LIMIT, SearchSettings


class MCPSessionTimeout(TimeoutError):
    def __init__(self, phase: str, seconds: float):
        self.phase = phase
        self.seconds = seconds
        super().__init__(f"Дедлайн MCP — {seconds} с, фаза — {phase}.")


@asynccontextmanager
async def evidence_session(*, timeout=30):
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "lab.vacancy_mcp"],
        env={
            key: os.environ[key]
            for key in ("LAB_DB", "QDRANT_URL", "VACANCY_SEARCH_MODE", "FASTEMBED_CACHE_PATH")
            if key in os.environ
        },
    )
    deadline = asyncio.timeout(timeout)
    phase = "инициализация"
    try:
        async with (
            deadline,
            stdio_client(parameters) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            phase = "вызов инструмента"
            yield session
            phase = "закрытие"
    except Exception as exc:
        # The stdio task group can wrap cleanup errors when the deadline cancels the session.
        if deadline.expired():
            raise MCPSessionTimeout(phase, timeout) from exc
        raise


async def call_search(snapshot_id, queries):
    if not queries:
        return []
    hybrid = SearchSettings.from_env().mode == "hybrid"
    timeout = 600 if hybrid else 30
    attempt_limit = 1 if hybrid else 2
    for attempt in range(1, attempt_limit + 1):
        paths = []
        try:
            async with evidence_session(timeout=timeout) as session:
                for batch in batched(queries, MCP_QUERY_LIMIT):
                    response = await session.call_tool(
                        "search_facts", {"snapshot_id": snapshot_id, "queries": list(batch)}
                    )
                    if response.isError or response.structuredContent is None:
                        raise RuntimeError("MCP не вернул результаты поиска фактов.")
                    found = response.structuredContent["paths"]
                    if len(found) != len(batch):
                        raise RuntimeError("MCP вернул неполную выдачу по поисковым запросам.")
                    paths.extend(found)
        except MCPSessionTimeout as exc:
            retry = attempt < attempt_limit
            trace.emit(
                "MCP · search_facts",
                "Тайм-аут MCP · повторяем поиск" if retry else "Тайм-аут MCP · поиск прерван",
                фаза=exc.phase, лимит_секунд=exc.seconds, попытка=attempt,
            )
            if not retry:
                raise
        else:
            return paths
