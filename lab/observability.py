"""Optional local Langfuse tracing for LangGraph runs."""

import logging
import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import lru_cache

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, SecretStr

logger = logging.getLogger(__name__)
active_client = ContextVar("observability_client", default=None)
METADATA_KEYS = {"run_id", "collection", "mode", "query_count", "transport"}


class TracingSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool
    base_url: AnyHttpUrl
    public_key: str
    secret_key: SecretStr

    @classmethod
    def from_env(cls):
        return cls.model_validate({
            "enabled": os.getenv("LANGFUSE_ENABLED", "false"),
            "base_url": os.getenv("LANGFUSE_BASE_URL", "http://localhost:3000"),
            "public_key": os.getenv("LANGFUSE_PUBLIC_KEY", "").strip(),
            "secret_key": os.getenv("LANGFUSE_SECRET_KEY", "").strip(),
        })


def mask_payload(data, **_):
    if isinstance(data, dict):
        return {key: value for key, value in data.items() if key in METADATA_KEYS}
    return "[redacted]"


@lru_cache(maxsize=1)
def _client(settings):
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.public_key,
        secret_key=settings.secret_key.get_secret_value(),
        base_url=str(settings.base_url).rstrip("/"),
        timeout=2,
        mask=mask_payload,
    )


@contextmanager
def _observation(client, name, **kwargs):
    stack = ExitStack()
    try:
        stack.enter_context(client.start_as_current_observation(name=name, as_type="span", **kwargs))
    except Exception as exc:
        logger.warning("Langfuse observation unavailable: %s", type(exc).__name__)
        yield False
        return
    try:
        yield True
    finally:
        try:
            stack.close()
        except Exception as exc:
            logger.warning("Langfuse observation could not close: %s", type(exc).__name__)


async def invoke_graph(graph, state, *, name, run_id):
    try:
        settings = TracingSettings.from_env()
        if not (settings.enabled and settings.public_key and settings.secret_key.get_secret_value()):
            config = None
        else:
            from langfuse.langchain import CallbackHandler

            client = _client(settings)
            context = {"trace_id": client.create_trace_id(seed=run_id)}
            config = {
                "run_name": name,
                "callbacks": [CallbackHandler(public_key=settings.public_key)],
                "metadata": {"run_id": run_id},
            }
    except Exception as exc:
        logger.warning("Langfuse setup unavailable: %s", type(exc).__name__)
        config = None

    if config is None:
        return await graph.ainvoke(state)

    with _observation(client, name, trace_context=context, metadata={"run_id": run_id}) as started:
        if not started:
            return await graph.ainvoke(state)
        token = active_client.set(client)
        try:
            return await graph.ainvoke(state, config=config)
        finally:
            active_client.reset(token)


@contextmanager
def qdrant_span(*, mode, collection, query_count, transport):
    client = active_client.get()
    if client is None:
        yield
        return
    with _observation(client, "qdrant.search", metadata={
        "mode": mode, "collection": collection, "query_count": query_count, "transport": transport,
    }):
        yield
