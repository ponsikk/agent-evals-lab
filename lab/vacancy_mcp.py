"""Local, read-only MCP tools for candidate evidence."""

from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from .vacancy_facts import Experience, load
from .vacancy_graph import evidence_paths
from .vacancy_retrieval import retrieve

server = FastMCP("vacancy-evidence")
Query = Annotated[str, Field(min_length=1, max_length=2000)]


class EvidencePath(BaseModel):
    vector: list[str]
    graph: dict[str, list[str]]
    fused: list[str]


class SearchResult(BaseModel):
    paths: list[EvidencePath]


class FactResult(BaseModel):
    id: str
    stable_id: str
    text: str
    quote: str
    employer: str | None = None
    role: str | None = None
    period: str | None = None
    experience: Experience


@server.tool()
def search_facts(
    snapshot_id: str,
    queries: Annotated[list[Query], Field(min_length=1, max_length=20)],
    experience: Experience | None = None,
) -> SearchResult:
    """Rank facts in a specific profile version. Optionally select an explicit experience type."""
    snapshot = load(snapshot_id)
    texts = {key: fact["text"] for key, fact in snapshot.items()}
    contexts = {key: fact["experience"] for key, fact in snapshot.items()}
    vectors = retrieve(
        texts, queries, snapshot=snapshot_id, experience_by_fact=contexts, experience=experience
    )
    scoped = texts if experience is None else {
        key: text for key, text in texts.items() if contexts[key] == experience
    }
    return SearchResult.model_validate({"paths": evidence_paths(scoped, queries, vectors)})


@server.tool()
def get_fact(snapshot_id: str, fact_id: str) -> FactResult:
    """Read the exact source quote and context from a specific profile version."""
    fact = load(snapshot_id).get(fact_id)
    if fact is None:
        raise ValueError("Факт не найден в указанном снимке.")
    return FactResult(id=fact_id, **fact)


if __name__ == "__main__":
    server.run(transport="stdio")
