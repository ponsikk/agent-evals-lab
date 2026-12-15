"""Contracts and ranking helpers for the bounded vacancy retrieval loop."""

from itertools import zip_longest
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .vacancy_atoms import CONTEXT, DURATION
from .vacancy_requirements import named_technologies
from .vacancy_retrieval import CANDIDATE_LIMIT, EVIDENCE_LIMIT, EvidencePath

MAX_SEARCH_ATTEMPTS = 2
SEARCH_OUTPUT_LIMIT = 1536
SEARCH_BATCH_SIZE = 15
QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class RetrievalQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=1)
    query: QueryText


class QueryRewrite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queries: list[RetrievalQuery] = Field(max_length=SEARCH_BATCH_SIZE)


class CriterionGrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=1)
    relevant_fact_ids: list[str] = Field(max_length=EVIDENCE_LIMIT)
    sufficient: bool


class RetrievalGrades(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grades: list[CriterionGrade] = Field(max_length=SEARCH_BATCH_SIZE)


def split_query(criterion, base_query, atoms):
    """Reuse extracted atoms and keep qualification modifiers tied to their subject."""
    parts = list(dict.fromkeys(atom.strip() for atom in atoms if atom.strip()))
    if len(parts) < 2:
        return [base_query]
    subject = next((part for part in parts if named_technologies(part)), criterion)
    queries = [
        f"{part} · {subject}" if subject != part and (DURATION.search(part) or CONTEXT.search(part)) else part
        for part in parts
    ]
    if len(queries) > 3:
        queries = [*queries[:2], ", ".join(queries[2:])]
    return [query[:2000] for query in queries]


def interleave(channels, limit):
    ids = (key for row in zip_longest(*channels) for key in row if key is not None)
    return list(dict.fromkeys(ids))[:limit]


def merge_paths(current, previous=None):
    """Balance candidates from subqueries and keep useful evidence from the first pass."""
    channels = [*current, previous] if previous is not None else current
    graph = {}
    for path in channels:
        for fact, links in path.graph.items():
            graph.setdefault(fact, [])
            graph[fact] = list(dict.fromkeys([*graph[fact], *links]))
    return EvidencePath(
        vector=interleave([path.vector for path in channels], CANDIDATE_LIMIT),
        graph=graph,
        fused=interleave([path.fused for path in channels], EVIDENCE_LIMIT),
        mode=current[0].mode,
    )
