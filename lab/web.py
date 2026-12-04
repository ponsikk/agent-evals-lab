import logging
import os
from datetime import UTC, datetime
from time import monotonic
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from . import storage
from .compare import compare
from .domain import BASE, CHANGE, Mode, Policy, demo_keys
from .evaluation import evaluate
from .flow import workflow
from .models import ready
from .reports import markdown

app = FastAPI(title="Agent Evals Lab", lifespan=None)
storage.init()
templates = Jinja2Templates(directory="lab/templates")
app.mount("/static", StaticFiles(directory="lab/static"), name="static")


class RunInput(BaseModel):
    previous: str | None = None
    mode: Mode = "demo"
    policy: Policy = "staged"
    brief: str = Field(default=BASE, min_length=1, max_length=60000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home(request: Request, previous: str | None = None):
    parent = lookup(previous) if previous else None
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "recent": storage.recent(),
            "live": ready(),
            "base": BASE,
            "changed": CHANGE,
            "parent": parent,
        },
    )


@app.post("/api/runs", status_code=201)
async def run(data: RunInput):
    if not data.brief.strip():
        raise HTTPException(422, "Введите бриф.")
    if data.mode == "demo":
        try:
            demo_keys(data.brief)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    elif not ready():
        raise HTTPException(409, "Для Live нужны ключ и две модели в .env.")
    parent = lookup(data.previous) if data.previous else None
    if parent and (parent["policy"], parent["mode"]) != (data.policy, data.mode):
        raise HTTPException(
            422, "Для сравнения версий выберите прежние режим и стратегию."
        )
    started = monotonic()
    try:
        s = await workflow.ainvoke(
            dict(
                **data.model_dump(exclude={"previous"}),
                parent_spec=parent["spec"] if parent else None,
                run_id=str(uuid4()),
            )
        )
    except Exception as exc:
        logging.getLogger("lab").warning("Run failure: %s", type(exc).__name__)
        raise HTTPException(
            502,
            "Ошибка выполнения. Проверьте доступность сметчика, провайдера и поддержку tool calling моделями.",
        ) from exc
    s.update(
        checks=evaluate(s),
        created=datetime.now(UTC).isoformat(timespec="microseconds"),
        seconds=round(monotonic() - started, 2),
        writer=os.getenv("WRITER_MODEL") if data.mode == "live" else "Сценарный автор",
        reviewer=(
            os.getenv("REVIEWER_MODEL") if data.mode == "live" else "Сценарный ревьюер"
        )
        if data.policy != "baseline"
        else "Без ревью",
    )
    if parent:
        s["comparison"] = compare(parent, s)
    storage.save(s)
    return s


@app.post("/start")
async def start(
    request: Request,
    mode: Annotated[Mode, Form()],
    policy: Annotated[Policy, Form()],
    fixture: str = Form("base"),
    brief: str = Form(""),
    previous: str = Form(""),
):
    try:
        source = (
            (CHANGE if fixture == "changed" else BASE)
            if mode == "demo"
            else brief.strip()
        )
        if not 1 <= len(source) <= 60000:
            raise HTTPException(422, "Введите бриф длиной от 1 до 60 000 символов.")
        s = await run(
            RunInput(mode=mode, policy=policy, brief=source, previous=previous or None)
        )
    except HTTPException as exc:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            status_code=exc.status_code,
            context={
                "recent": storage.recent(),
                "live": ready(),
                "error": exc.detail,
                "base": BASE,
                "changed": CHANGE,
                "brief": brief,
            },
        )
    return RedirectResponse("/runs/" + s["run_id"], status_code=303)


def lookup(key):
    s = storage.get(key)
    if not s:
        raise HTTPException(404)
    return s


@app.get("/runs/{key}")
def result(request: Request, key: str):
    return templates.TemplateResponse(
        request=request, name="result.html", context={"s": lookup(key)}
    )


@app.get("/api/runs/{key}")
def fetch(key: str):
    return lookup(key)


@app.get("/runs/{key}/{kind}.md")
def download(key: str, kind: str):
    if kind not in ("spec", "audit"):
        raise HTTPException(404)
    return PlainTextResponse(
        markdown(lookup(key), kind),
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{kind}.md"'},
    )
