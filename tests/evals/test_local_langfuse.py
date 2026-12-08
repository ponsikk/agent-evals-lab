"""Exercise Langfuse callbacks with local OTel spans and a fake chat model."""

import asyncio
from typing import TypedDict
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.graph import END, START, StateGraph
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from lab import observability


@pytest.mark.parametrize("enabled,secret", [("false", "sk-lf-mock"), ("true", "")])
def test_disabled_or_missing_keys_keeps_graph_callable(monkeypatch, enabled, secret):
    monkeypatch.setenv("LANGFUSE_ENABLED", enabled)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-mock")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", secret)
    initialize = Mock(side_effect=AssertionError("No SDK initialization expected"))
    monkeypatch.setattr(observability, "_client", initialize)
    graph = Mock(ainvoke=AsyncMock(return_value={"completed": True}))
    state = {"brief": "private data"}

    assert asyncio.run(observability.invoke_graph(graph, state, name="vacancy", run_id="fixture")) == {
        "completed": True,
    }
    graph.ainvoke.assert_awaited_once_with(state)
    initialize.assert_not_called()


def test_sdk_setup_error_does_not_interrupt_or_repeat_graph(monkeypatch):
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-mock")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-mock")
    monkeypatch.setattr(observability, "_client", Mock(side_effect=RuntimeError("Test setup failure")))
    graph = Mock(ainvoke=AsyncMock(return_value={"completed": True}))
    state = {"brief": "private data"}

    assert asyncio.run(observability.invoke_graph(graph, state, name="vacancy", run_id="fixture")) == {
        "completed": True,
    }
    graph.ainvoke.assert_awaited_once_with(state)


def test_trace_contains_graph_search_and_fake_generation(monkeypatch):
    from langfuse import Langfuse
    from langfuse._client import span_processor
    from opentelemetry.sdk.trace import TracerProvider

    public_key = "pk-lf-otel-fixture"
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public_key)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-otel-fixture")
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(span_processor, "OTLPSpanExporter", lambda **_: exporter)
    client = Langfuse(
        public_key=public_key, secret_key="sk-lf-otel-fixture",
        base_url="http://127.0.0.1:1", tracer_provider=TracerProvider(),
        mask=observability.mask_payload,
    )
    monkeypatch.setattr(observability, "_client", lambda settings: client)

    class State(TypedDict):
        input: str
        output: str

    async def search_node(state):
        with observability.qdrant_span(mode="hash", collection="vacancy_facts_v1", query_count=1, transport="mcp"):
            await asyncio.sleep(0)
        response = await FakeListChatModel(responses=["private-model-output"]).ainvoke(state["input"])
        return {"output": response.content}

    graph = StateGraph(State)
    graph.add_node("search", search_node)
    graph.add_edge(START, "search")
    graph.add_edge("search", END)
    try:
        result = asyncio.run(observability.invoke_graph(
            graph.compile(), {"input": "private-candidate-data"},
            name="vacancy", run_id="tracing-fixture",
        ))
        assert result["output"] == "private-model-output"
        client.flush()
        spans = exporter.get_finished_spans()
        assert {"vacancy", "search", "qdrant.search"} <= {span.name for span in spans}
        assert any(span.attributes.get("langfuse.observation.type") == "generation" for span in spans)
        assert len({span.context.trace_id for span in spans}) == 1
        assert "tracing-fixture" in str([span.attributes for span in spans])
        assert "private-candidate-data" not in str([span.attributes for span in spans])
        assert "private-model-output" not in str([span.attributes for span in spans])
    finally:
        client.shutdown()
