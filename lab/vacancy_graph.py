"""Two-hop mention graph and reciprocal-rank fusion for résumé evidence."""

import re
from collections import defaultdict

# Search synonyms only. A mention is a retrieval candidate, not proof of experience.
PRACTICES = {
    "Code review": (
        "code review", "code reviews", "code-review", "code-reviews", "review code", "reviewing code",
        "код-ревью", "код ревью", "кодревью", "ревью кода", "ревьюить код", "проверка кода",
    ),
    "Debugging": (
        "debugging", "debug", "debugged", "debugger", "отладка", "отладку", "отладкой",
        "отладки", "отлаживал", "отлаживала", "дебаг", "дебаггинг",
    ),
    "Agile ceremonies": (
        "agile ceremonies", "scrum ceremonies", "agile-церемонии", "agile-церемониях",
        "церемонии agile", "церемониях agile", "scrum-церемонии", "церемонии scrum",
    ),
    "Writing tests": (
        "write tests", "writing tests", "wrote tests", "написание тестов", "писал тесты",
        "писала тесты", "пишу тесты", "разработка тестов",
    ),
    "Unit testing": (
        "unit tests", "unit testing", "unit test", "unit-тесты", "юнит-тесты",
        "модульные тесты", "модульное тестирование", "модульных тестов",
    ),
    "System design": (
        "system design", "systems design", "designing systems", "проектирование систем",
        "проектировал системы", "проектировала системы", "системный дизайн",
    ),
    "Mentoring": (
        "mentor", "mentored", "mentoring", "mentorship", "наставничество", "наставником",
        "менторинг", "менторство", "менторил", "менторила",
    ),
    "Performance tuning": (
        "performance tuning", "performance optimization", "performance optimisation",
        "оптимизация производительности", "оптимизировал производительность",
        "оптимизировала производительность", "повышение производительности",
    ),
}
DASHES = str.maketrans("‐‑‒–—", "-----")

ALIASES = {
    **PRACTICES,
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
# Broader semantic neighbors belong only in retrieval, never in literal skill checks.
SEARCH_ONLY = {
    "Product support": (
        "support a live product", "supporting a live product", "production support",
        "maintained a live service", "поддержка готового продукта", "поддержка продукта",
        "поддерживал продукт", "сопровождение продукта",
    ),
    "Documentation": (
        "technical documentation", "document technical", "техническая документация",
        "технической документации", "техническую документацию",
    ),
    "Refactoring": (
        "maintainable code", "easy to maintain", "refactored", "refactoring", "рефакторинг",
    ),
    "External integration": (
        "external services", "third-party services", "сторонние сервисы", "сторонние интеграции",
        "внешними сервисами", "внешних сервисов", "внешними api",
    ),
}
CANONICAL = {alias: name for name, aliases in {**ALIASES, **SEARCH_ONLY}.items() for alias in aliases}
MENTIONS = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(a) for a in sorted(CANONICAL, key=len, reverse=True))
    + r")(?!\w)",
    re.IGNORECASE,
)


def entities(text, *, search=False):
    normalized = " ".join(text.translate(DASHES).split())
    found = {CANONICAL[m.group().lower()] for m in MENTIONS.finditer(normalized)}
    if "A2A" in found:
        found.add("Взаимодействие агентов")
    return found if search else found - SEARCH_ONLY.keys()


def explicit_practice(phrase):
    """Match a complete short practice, never a substring in a longer claim."""
    normalized = " ".join(phrase.translate(DASHES).casefold().strip(" .;").split())
    entity = CANONICAL.get(normalized)
    return entity if entity in PRACTICES or entity == "Product support" else None


def practice_sources(facts):
    result = defaultdict(list)
    for key, line in facts.items():
        # The profile importer prefixes each fact with a single role and date range.
        body = re.sub(r"^[^\n]+ · [^\n]+ \([^)]+\) — ", "", line, count=1)
        practice = explicit_practice(body)
        if practice:
            result[practice].append(key)
    return result


def technology_paths(facts, criteria):
    by_entity = defaultdict(list)
    for key, fact in facts.items():
        for entity in entities(fact, search=True):
            by_entity[entity].append(key)
    for criterion in criteria:
        paths = defaultdict(list)
        for entity in sorted(entities(criterion, search=True)):
            for key in by_entity[entity]:
                paths[key].append(entity)
        yield dict(paths)


def fuse_rankings(vector_ids, paths, limit):
    if not paths:
        return vector_ids[:limit]
    graph_ids = sorted(paths, key=lambda key: (-len(paths[key]), key))
    scores = defaultdict(float)
    for channel in (vector_ids, graph_ids):
        for rank, key in enumerate(channel, 1):
            scores[key] += 1 / (60 + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))[:limit]


def evidence_paths(facts, criteria, vector_lists):
    results = []
    for paths, vector_ids in zip(technology_paths(facts, criteria), vector_lists, strict=True):
        ranked = fuse_rankings(vector_ids, paths, 5)
        results.append({"vector": vector_ids, "graph": paths, "fused": ranked})
    return results
