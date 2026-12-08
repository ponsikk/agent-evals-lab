"""Two-hop mention graph and reciprocal-rank fusion for résumé evidence."""

import re
from collections import defaultdict

ALIASES = {
    "GraphRAG": ("graphrag", "graph rag", "graph-rag", "графовый rag"),
    "RAG": ("rag",),
    "PostgreSQL": ("postgresql", "postgres", "постгрес"),
    "Kubernetes": ("kubernetes", "k8s"),
    "Python": ("python", "питон"),
    "FastAPI": ("fastapi",),
    "Qdrant": ("qdrant",),
    "A2A": ("a2a",),
    "Взаимодействие агентов": (
        "multi-agent", "multi agent", "multiagent", "мультиагентный",
        "мультиагентные", "мультиагентных", "многоагентный",
        "многоагентные", "взаимодействие двух агентов", "взаимодействие агентов"
    ),
    "Neo4j": ("neo4j",),
    "LangGraph": ("langgraph",),
    "MCP": ("mcp",),
}
CANONICAL = {alias: name for name, aliases in ALIASES.items() for alias in aliases}
MENTIONS = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(a) for a in sorted(CANONICAL, key=len, reverse=True))
    + r")(?!\w)",
    re.IGNORECASE,
)


def entities(text):
    found = {CANONICAL[m.group().lower()] for m in MENTIONS.finditer(text)}
    if "A2A" in found:
        found.add("Взаимодействие агентов")
    return found


def technology_paths(facts, criteria):
    by_entity = defaultdict(list)
    for key, fact in facts.items():
        for entity in entities(fact):
            by_entity[entity].append(key)
    for criterion in criteria:
        paths = defaultdict(list)
        for entity in sorted(entities(criterion)):
            for key in by_entity[entity]:
                paths[key].append(entity)
        yield dict(paths)


def evidence_paths(facts, criteria, vector_lists):
    results = []
    for paths, vector_ids in zip(technology_paths(facts, criteria), vector_lists, strict=True):
        graph_ids = sorted(paths, key=lambda key: (-len(paths[key]), key))
        scores = defaultdict(float)
        for channel in (vector_ids, graph_ids):
            for rank, key in enumerate(channel, 1):
                scores[key] += 1 / (60 + rank)
        ranked = sorted(scores, key=lambda key: (-scores[key], key))[:5]
        results.append({"vector": vector_ids, "graph": paths, "fused": ranked})
    return results
