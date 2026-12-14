import json
import os
from urllib.parse import urlsplit

from langchain_openai import ChatOpenAI


def ready() -> bool:
    return all(
        os.getenv(k) for k in ("MODEL_API_KEY", "WRITER_MODEL", "REVIEWER_MODEL")
    )


def model_actor(role):
    host = urlsplit(
        os.getenv("MODEL_BASE_URL", "https://openrouter.ai/api/v1")
    ).hostname
    provider = "OpenRouter" if host == "openrouter.ai" else "LLM API"
    return f"LangChain · {provider} · {os.getenv(role + '_MODEL', role)}"


def chat(role: str, *, max_tokens: int | None = None, max_retries: int = 1):
    if not os.getenv("MODEL_API_KEY") or not os.getenv(role + "_MODEL"):
        raise ValueError(f"Для Live заполните MODEL_API_KEY и {role}_MODEL.")
    return ChatOpenAI(
        model=os.environ[role + "_MODEL"],
        api_key=os.environ["MODEL_API_KEY"],
        base_url=os.getenv("MODEL_BASE_URL", "https://openrouter.ai/api/v1"),
        timeout=60,
        max_retries=max_retries,
        temperature=0,
        max_tokens=max_tokens,
    )


async def structured(role: str, schema, instruction: str, payload: dict):
    model = chat(role).with_structured_output(schema, method="function_calling")
    return await model.ainvoke(
        [
            ("system", instruction + " Ответ на русском языке."),
            ("human", json.dumps(payload, ensure_ascii=False)),
        ]
    )
