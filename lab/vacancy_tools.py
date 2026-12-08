"""Call the local evidence tools over MCP stdio."""

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from itertools import batched

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .vacancy_retrieval import MCP_QUERY_LIMIT, SearchSettings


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
    async with (
        asyncio.timeout(timeout),
        stdio_client(parameters) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        yield session


async def call_search(snapshot_id, queries):
    if not queries:
        return []
    timeout = 600 if SearchSettings.from_env().mode == "hybrid" else 30
    paths = []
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
    return paths
