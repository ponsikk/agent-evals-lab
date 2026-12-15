import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from time import monotonic
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, Form, HTTPException, Request
from fastapi.responses import PlainTextResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from . import activity, desktop_session, semantic, storage, vacancies, vacancy_lab
from .compare import compare
from .domain import BASE, CHANGE, RECOVERY, Mode, Policy, demo_keys
from .finding_eval import LABELS, final_review_eval, finding_id
from .flow import workflow
from .models import ready
from .observability import invoke_graph
from .reports import markdown


@asynccontextmanager
async def lifespan(app):
    storage.init()
    vacancies.init()
    activity.init()
    for key, _, _ in activity.unfinished():
        if storage.get(key) or vacancies.report_exists(key):
            activity.emit(key, "SQLite", "Отчёт сохранён", "done")
        else:
            activity.emit(
                key, "Стенд", "Выполнение прервано перезапуском сервиса", "failed"
            )
    yield


app = FastAPI(title="Agent Evals Lab", docs_url="/docs/swagger", lifespan=lifespan)
app.include_router(vacancy_lab.router)
app.include_router(vacancies.router)
app.include_router(desktop_session.router)
app.add_middleware(desktop_session.CancelDesktopRuns)
templates = Jinja2Templates(directory="lab/templates")
app.mount("/static", StaticFiles(directory="lab/static"), name="static")


class RunInput(BaseModel):
    previous: str | None = None
    mode: Mode = "demo"
    policy: Policy = "staged"
    brief: str = Field(default=BASE, min_length=1, max_length=60000)


@app.get("/docs", include_in_schema=False)
def documentation(request: Request):
    return templates.TemplateResponse(request=request, name="docs.html")


@app.get("/semantic")
def semantic_index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="semantic.html",
        context={
            "brief": semantic.BRIEF,
            "cases": semantic.CASES,
            "model": os.getenv("REVIEWER_MODEL"),
            "ready": bool(os.getenv("MODEL_API_KEY") and os.getenv("REVIEWER_MODEL")),
            "latest": storage.latest_semantic_id(),
        },
    )


@app.post("/semantic")
async def semantic_start():
    if not os.getenv("MODEL_API_KEY") or not os.getenv("REVIEWER_MODEL"):
        raise HTTPException(409, "Для теста нужны MODEL_API_KEY и REVIEWER_MODEL")
    report = await semantic.run_suite()
    storage.save_semantic(report)
    return RedirectResponse("/semantic/" + report["id"], status_code=303)


@app.get("/api/semantic/{key}")
def semantic_result(key: str):
    report = storage.get_semantic(key)
    if report is None:
        raise HTTPException(404)
    return report


@app.get("/semantic/{key}")
def semantic_report(request: Request, key: str):
    return templates.TemplateResponse(
        request=request,
        name="semantic.html",
        context={"report": semantic_result(key), "labels": semantic.LABELS},
    )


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
            "pending": activity.unfinished(include_errors=True, kind="estimate"),
            "live": ready(),
            "base": BASE,
            "changed": CHANGE,
            "recovery": RECOVERY,
            "parent": parent,
        },
    )


def validate_run(data: RunInput):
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
    return parent


async def execute(data, parent, key):
    started = monotonic()
    try:
        s = await invoke_graph(
            workflow,
            dict(
                **data.model_dump(exclude={"previous"}),
                parent_spec=parent["spec"] if parent else None,
                run_id=key,
            ),
            name="estimate", run_id=key,
        )
    except Exception as exc:
        logging.getLogger("lab").warning("Run failure: %s", type(exc).__name__)
        raise HTTPException(
            502,
            "Ошибка выполнения. Проверьте доступность сметчика, провайдера и поддержку tool calling моделями.",
        ) from exc
    s.update(
        review_eval=final_review_eval(s),
        created=datetime.now(UTC).isoformat(timespec="microseconds"),
        seconds=round(monotonic() - started, 2),
        writer=os.getenv("WRITER_MODEL") if data.mode == "live" else "Сценарный автор",
        reviewer=" + ".join(
            dict.fromkeys(
                a["model"] for h in s["history"] for a in h.get("assessments", [])
            )
        )
        or "Без ревью",
    )
    if parent:
        s["comparison"] = compare(parent, s)
    storage.save(s)
    activity.emit(key, "SQLite", "Отчёт сохранён", "done")
    return s


async def tracked_run(data, parent, key):
    try:
        return await execute(data, parent, key)
    except asyncio.CancelledError:
        activity.emit(
            key, "Десктоп", "Запуск остановлен при закрытии окна", "cancelled"
        )
        raise
    except Exception:
        activity.emit(
            key,
            "Стенд",
            "Запуск завершился ошибкой. Проверьте доступность провайдера и сметчика.",
            "failed",
        )
        raise


async def background_run(data, parent, key):
    try:
        await tracked_run(data, parent, key)
    except Exception:  # noqa: BLE001 -- the terminal failure is already persisted
        logging.getLogger("lab").warning("Background run failed: %s", key)


@app.post("/api/runs", status_code=201)
async def run(data: RunInput):
    parent = validate_run(data)
    key = str(uuid4())
    activity.begin(key, data.brief)
    return await tracked_run(data, parent, key)


@app.get("/runs/{key}/activity")
def show_activity(request: Request, key: str):
    if not activity.status(key):
        raise HTTPException(404)
    return templates.TemplateResponse(
        request=request, name="activity.html", context={"key": key}
    )


@app.get("/api/runs/{key}/events")
async def stream_events(key: str, request: Request):
    if not activity.status(key):
        raise HTTPException(404)
    try:
        start = max(0, int(request.headers.get("Last-Event-ID", "0")))
    except ValueError as exc:
        raise HTTPException(400, "Некорректный идентификатор события") from exc

    async def stream():
        cursor = start
        idle = 0
        while not await request.is_disconnected():
            state = activity.status(key)
            rows = activity.events_after(key, cursor)
            for cursor, payload in rows:
                yield f"id: {cursor}\ndata: {payload}\n\n"
            if rows:
                idle = 0
                continue
            if state != "running":
                break
            if idle % 40 == 0:
                yield ": heartbeat\n\n"
            idle += 1
            await asyncio.sleep(0.25)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/start")
async def start(
    request: Request,
    background: BackgroundTasks,
    mode: Annotated[Mode, Form()],
    policy: Annotated[Policy, Form()],
    watch: bool = Form(False),
    fixture: str = Form("base"),
    brief: str = Form(""),
    previous: str = Form(""),
):
    try:
        source = (
            {"base": BASE, "changed": CHANGE, "recovery": RECOVERY}.get(fixture, BASE)
            if mode == "demo"
            else brief.strip()
        )
        if not 1 <= len(source) <= 60000:
            raise HTTPException(422, "Введите бриф длиной от 1 до 60 000 символов.")
        data = RunInput(
            mode=mode, policy=policy, brief=source, previous=previous or None
        )
        if watch:
            parent = validate_run(data)
            key = str(uuid4())
            activity.begin(key, source)
            background.add_task(background_run, data, parent, key)
            return RedirectResponse(f"/runs/{key}/activity", status_code=303)
        s = await run(data)
    except HTTPException as exc:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            status_code=exc.status_code,
            context={
                "recent": storage.recent(),
                "live": ready(),
                "error": exc.detail,
                "chosen_mode": mode,
                "chosen_policy": policy,
                "chosen_fixture": fixture,
                "parent": storage.get(previous) if previous else None,
                "base": BASE,
                "changed": CHANGE,
                "recovery": RECOVERY,
                "brief": brief,
            },
        )
    return RedirectResponse("/runs/" + s["run_id"], status_code=303)


def lookup(key):
    s = storage.get(key)
    if not s:
        raise HTTPException(404)
    if "review_eval" not in s:
        s["review_eval"] = final_review_eval(s)
    if s["review_eval"]:
        labels = storage.finding_labels(key)
        for item in s["review_eval"]["items"]:
            item["id"] = finding_id(item["issue"])
            item["label"] = labels.get(item["id"])
    return s


@app.post("/runs/{key}/feedback/{item_id}")
def save_feedback(
    key: str, item_id: str, label: Annotated[Literal["useful", "noise"], Form()]
):
    review = lookup(key)["review_eval"]
    if not review or not any(item["id"] == item_id for item in review["items"]):
        raise HTTPException(404)
    storage.label_finding(key, item_id, label)
    return RedirectResponse(f"/runs/{key}#feedback-{item_id}", status_code=303)


@app.get("/runs/{key}/feedback.jsonl")
def feedback_examples(key: str):
    s = lookup(key)
    review = s["review_eval"] or {"items": []}
    rows = (
        {
            "run_id": key,
            "brief": s["brief"],
            "spec": s["spec"],
            "estimate": s["estimate"],
            "finding": item,
        }
        for item in review["items"]
        if item["label"]
    )
    return PlainTextResponse(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="feedback.jsonl"'},
    )


@app.get("/runs/{key}")
def result(request: Request, key: str):
    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "labels": LABELS,
            "s": lookup(key),
            "has_activity": activity.status(key) is not None,
        },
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
