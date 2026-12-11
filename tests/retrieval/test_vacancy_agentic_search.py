"""Stage 2 graph and its retry budget with mocked model and search responses."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lab import vacancy_flow as flow, vacancy_tools

QUOTE = "Опыт с Docker и Kubernetes."
FACTS = {
    "F1": "Использовал Docker для развёртывания.",
    "F2": "Разрабатывал Android-приложение.",
    "F3": "Использовал Kubernetes для оркестрации.",
}


def paths(*groups):
    return [{"vector": ids, "graph": {}, "fused": ids} for ids in groups]


def run_case(monkeypatch, *, enough=False, repeated=False, retry_error=False):
    first = paths(["F1"], ["F2"])
    second = TimeoutError("Изолированный сбой поиска") if retry_error else paths(["F3", "F1"])
    search = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr(flow, "call_search", search)
    models = []

    async def ask(role, schema, instruction, payload):
        models.append((schema.__name__, payload))
        match schema.__name__:
            case "Criteria":
                return schema.model_validate({
                    "language": "ru",
                    "requirements": [{"quote": QUOTE, "priority": "required", "category": "hard_skill"}],
                })
            case "RetrievalGrades":
                initial = search.await_count == 1
                ids = ["F1", "F99"] if initial else ["F3", "F99"]
                return schema.model_validate({
                    "grades": [{"index": 1, "relevant_fact_ids": ids, "sufficient": enough}],
                })
            case "QueryRewrite":
                query = "Docker" if repeated else "Kubernetes container orchestration"
                return schema.model_validate({"queries": [{"index": 1, "query": query}]})
            case "AtomicDraft":
                atoms = [
                    {"check": "Docker", "status": "missing"},
                    {"check": "Kubernetes", "status": "missing"},
                ]
                return schema.model_validate({
                    "matches": [{"index": 1, "explanation": "Проверено", "sub_checks": atoms}],
                    "resume": "Профиль", "letter": "Письмо",
                })
            case "Audit":
                return schema(issues=[])
            case _:
                pytest.fail(f"Unexpected schema {schema.__name__}")

    monkeypatch.setattr(flow, "ask", ask)
    result = asyncio.run(flow.workflow.ainvoke({
        "mode": "live", "text": QUOTE, "language": "ru",
        "facts": FACTS, "fact_snapshot": "fixed-snapshot",
    }))
    return result, search, dict(models)


def test_enough_evidence_stops_after_one_search(monkeypatch):
    result, search, models = run_case(monkeypatch, enough=True)
    assert search.await_count == result["search_attempts"] == 1
    assert search.await_args.args == ("fixed-snapshot", ["Docker", "Kubernetes"])
    assert models["AtomicDraft"]["candidate_ids"] == [["F1"]]
    assert "QueryRewrite" not in models
    assert [item["node"] for item in result["execution_steps"]] == [
        "extract", "decompose_query", "search", "grade_retrieval", "draft", "audit",
    ]


def test_repeat_stops_at_two_even_with_insufficient_evidence(monkeypatch):
    result, search, models = run_case(monkeypatch)
    assert search.await_count == result["search_attempts"] == 2
    assert search.await_args.args == ("fixed-snapshot", ["Kubernetes container orchestration"])
    assert set(models["AtomicDraft"]["candidate_ids"][0]) == {"F1", "F3"}
    assert [item["node"] for item in result["execution_steps"]] == [
        "extract", "decompose_query", "search", "grade_retrieval", "rewrite_query",
        "search", "grade_retrieval", "draft", "audit",
    ]


@pytest.mark.parametrize("repeated,retry_error,attempts", [(True, False, 1), (False, True, 2)])
def test_unchanged_query_or_retry_error_keeps_first_round(monkeypatch, repeated, retry_error, attempts):
    result, search, models = run_case(monkeypatch, repeated=repeated, retry_error=retry_error)
    assert search.await_count == result["search_attempts"] == attempts
    assert models["AtomicDraft"]["candidate_ids"] == [["F1"]]


def test_mcp_batches_queries_in_one_session(monkeypatch):
    def reply(tool, payload):
        assert tool == "search_facts"
        assert payload["snapshot_id"] == "fixed-snapshot"
        return SimpleNamespace(isError=False, structuredContent={"paths": paths(*[
            [query] for query in payload["queries"]
        ])})

    tool = AsyncMock(side_effect=reply)
    connections = []

    @asynccontextmanager
    async def session(**params):
        connections.append(params)
        yield SimpleNamespace(call_tool=tool)

    monkeypatch.setattr(vacancy_tools, "evidence_session", session)
    queries = [f"query {index}" for index in range(45)]
    result = asyncio.run(vacancy_tools.call_search("fixed-snapshot", queries))
    assert [path["fused"][0] for path in result] == queries
    assert len(connections) == 1
    assert [len(call.args[1]["queries"]) for call in tool.await_args_list] == [20, 20, 5]


def test_mcp_deadline_is_explicit_when_transport_wraps_cancellation(monkeypatch):
    @asynccontextmanager
    async def stdio(_):
        try:
            yield None, None
        except asyncio.CancelledError:
            raise ExceptionGroup("MCP stopped", [RuntimeError("transport closing")]) from None

    @asynccontextmanager
    async def client_session(*_):
        yield SimpleNamespace(initialize=lambda: asyncio.Future())

    async def probe():
        async with vacancy_tools.evidence_session(timeout=0):
            pytest.fail("Сессия не должна успеть инициализироваться")

    monkeypatch.setattr(vacancy_tools, "stdio_client", stdio)
    monkeypatch.setattr(vacancy_tools, "ClientSession", client_session)
    with pytest.raises(TimeoutError, match="инициализация"):
        asyncio.run(probe())


@pytest.mark.parametrize("mode,failures,expected_attempts", [
    ("hash", 1, 2),
    ("hash", 2, 2),
    ("hybrid", 1, 1),
])
def test_mcp_retries_only_within_hash_timeout_budget(monkeypatch, mode, failures, expected_attempts):
    monkeypatch.setenv("VACANCY_SEARCH_MODE", mode)
    calls = []
    events = []

    @asynccontextmanager
    async def session(*, timeout):
        async def call_tool(tool, payload):
            calls.append((tool, payload))
            if len(calls) <= failures:
                raise vacancy_tools.MCPSessionTimeout("вызов инструмента", timeout)
            return SimpleNamespace(isError=False, structuredContent={"paths": paths(["F1"])})
        yield SimpleNamespace(call_tool=call_tool)

    monkeypatch.setattr(vacancy_tools, "evidence_session", session)
    monkeypatch.setattr(vacancy_tools.trace, "emit", lambda actor, message, **details: events.append(details))
    if failures < expected_attempts:
        assert asyncio.run(vacancy_tools.call_search("fixture", ["Python"])) == paths(["F1"])
    else:
        with pytest.raises(vacancy_tools.MCPSessionTimeout):
            asyncio.run(vacancy_tools.call_search("fixture", ["Python"]))
    assert calls == [
        ("search_facts", {"snapshot_id": "fixture", "queries": ["Python"]})
    ] * expected_attempts
    assert [event["попытка"] for event in events] == list(range(1, failures + 1))


@pytest.mark.parametrize("failure", [RuntimeError("tool failure"), asyncio.CancelledError()])
def test_mcp_does_not_repeat_regular_errors_or_cancelled_runs(monkeypatch, failure):
    monkeypatch.setenv("VACANCY_SEARCH_MODE", "hash")
    tool = AsyncMock(side_effect=failure)

    @asynccontextmanager
    async def session(**_):
        yield SimpleNamespace(call_tool=tool)

    monkeypatch.setattr(vacancy_tools, "evidence_session", session)
    with pytest.raises(type(failure)):
        asyncio.run(vacancy_tools.call_search("fixture", ["Python"]))
    tool.assert_awaited_once()


def test_rewrite_only_changes_uncovered_requirements(monkeypatch):
    async def ask(role, schema, instruction, payload):
        assert [item["index"] for item in payload["requirements"]] == [2]
        return schema.model_validate({"queries": [
            {"index": 1, "query": "unrequested query"},
            {"index": 2, "query": "k8s"},
            {"index": 2, "query": "k8s cluster operations"},
        ]})

    monkeypatch.setattr(flow, "ask", ask)
    after = asyncio.run(flow.rewrite_query({
        "retry_indices": [2],
        "criteria": ["Docker", "Kubernetes"],
        "active_queries": [{"index": 1, "query": "Docker"}, {"index": 2, "query": "Kubernetes"}],
    }))
    assert after["active_queries"] == [{"index": 2, "query": "k8s cluster operations"}]


def test_decomposition_keeps_duration_and_context_tied_to_the_subject():
    query = "Коммерческий опыт TypeScript от 5 лет"
    state = asyncio.run(flow.decompose_query({
        "criteria": [query],
        "criterion_sub_checks": [["TypeScript", "от 5 лет", "Коммерческий"]],
    }))
    assert [item["query"] for item in state["active_queries"]] == [
        "TypeScript", "от 5 лет · TypeScript", "Коммерческий · TypeScript",
    ]
