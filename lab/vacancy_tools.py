"""Call the local evidence tools over MCP stdio."""

import asyncio
import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def evidence_session():
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "lab.vacancy_mcp"],
        env={
            key: os.environ[key]
            for key in ("LAB_DB", "QDRANT_URL")
            if key in os.environ
        },
    )
    async with (
        asyncio.timeout(30),
        stdio_client(parameters) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        yield session


async def call_search(snapshot_id, queries):
    async with evidence_session() as session:
        response = await session.call_tool(
            "search_facts", {"snapshot_id": snapshot_id, "queries": queries}
        )
    if response.isError or response.structuredContent is None:
        raise RuntimeError("MCP не вернул результаты поиска фактов.")
    return response.structuredContent["paths"]
