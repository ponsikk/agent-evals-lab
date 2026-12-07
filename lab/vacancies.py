import json
import logging
import os
import re
from contextlib import closing
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import PlainTextResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from . import storage, vacancy_evals
from .vacancy_flow import DEMO_FACTS, DEMO_JOB, workflow
from .vacancy_links import read_vacancy_link
from .vacancy_sources import rvc_link, rvc_search, telegram_message

router = APIRouter(prefix="/vacancies")
templates = Jinja2Templates(directory="lab/templates")


def init():
    with closing(storage.connect()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS vacancy_profile (
            id INTEGER PRIMARY KEY CHECK (id=1), facts TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS vacancy_reports (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, report TEXT NOT NULL, approved INTEGER NOT NULL DEFAULT 0)""")


def home(request, **extra):
    with closing(storage.connect()) as db:
        profile = db.execute("SELECT facts FROM vacancy_profile WHERE id=1").fetchone()
        recent = db.execute(
            "SELECT id,title FROM vacancy_reports ORDER BY rowid DESC LIMIT 8"
        ).fetchall()
    return templates.TemplateResponse(
        request=request,
        name="vacancies.html",
        context={
            "profile_facts": profile[0] if profile else "",
            "demo_job": DEMO_JOB,
            "demo_facts": DEMO_FACTS,
            "recent": recent,
            "live": all(
                os.getenv(k)
                for k in ("MODEL_API_KEY", "WRITER_MODEL", "REVIEWER_MODEL")
            ),
            **extra,
        },
    )


def fact_lines(text):
    lines = list(
        dict.fromkeys(line.strip() for line in text.splitlines() if line.strip())
    )
    if not 1 <= len(lines) <= 80:
        raise HTTPException(422, "Укажите от 1 до 80 фактов опыта, по одному в строке.")
    return lines


@router.post("/profile")
def save_profile(facts: Annotated[str, Form(max_length=16000)]):
    cleaned = "\n".join(fact_lines(facts))
    with closing(storage.connect()) as db, db:
        db.execute(
            """INSERT INTO vacancy_profile(id,facts) VALUES(1,?)
                      ON CONFLICT(id) DO UPDATE SET facts=excluded.facts""",
            (cleaned,),
        )
    return RedirectResponse("/vacancies#analyze", status_code=303)


@router.get("")
def index(request: Request, ref: str = "", title: str = ""):
    return home(request, ref=rvc_link(ref), title=title[:200])


@router.post("/search")
async def search(
    request: Request,
    query: Annotated[str, Form(min_length=2, max_length=500)],
    country: Annotated[str, Form(max_length=2)] = "",
):
    country = country.strip().upper()
    if country and not re.fullmatch(r"[A-Z]{2}", country):
        raise HTTPException(422, "Укажите двухбуквенный код страны поиска.")
    try:
        cards, note = await rvc_search(query.strip(), country)
    except Exception as exc:  # noqa: BLE001 -- the manual import stays available when RVC is down
        logging.getLogger(__name__).warning("RVC search failed: %s", type(exc).__name__)
        cards, note = (
            [],
            "RVC сейчас не вернул карточки. Поиск можно повторить или вставить описание вручную.",
        )
    return home(request, cards=cards, note=note, query=query, country=country)


@router.post("/analyze")
async def analyze(
    request: Request,
    mode: Annotated[Literal["demo", "live"], Form()],
    benchmark: Annotated[bool, Form()] = False,
    text: Annotated[str, Form(max_length=35000)] = "",
    facts: Annotated[str, Form(max_length=16000)] = "",
    title: Annotated[str, Form(max_length=200)] = "",
    ref: Annotated[str, Form(max_length=2000)] = "",
    source: Annotated[Literal["manual", "telegram", "rvc", "link"], Form()] = "manual",
    language: Annotated[Literal["auto", "ru", "en"], Form()] = "auto",
):
    if (
        benchmark
        and mode == "live"
        and not all(
            os.getenv(k) for k in ("MODEL_API_KEY", "WRITER_MODEL", "REVIEWER_MODEL")
        )
    ):
        raise HTTPException(409, "Настройте модели автора и ревьюера.")
    if mode == "demo" or benchmark:
        text, facts, title, source, ref, language = (
            DEMO_JOB,
            DEMO_FACTS,
            "Python-разработчик · учебная вакансия",
            "manual",
            "",
            "ru",
        )
    else:
        if not all(
            os.getenv(k) for k in ("MODEL_API_KEY", "WRITER_MODEL", "REVIEWER_MODEL")
        ):
            raise HTTPException(409, "Настройте модели автора и ревьюера.")
        if source == "link":
            with closing(storage.connect()) as db:
                row = db.execute(
                    "SELECT facts FROM vacancy_profile WHERE id=1"
                ).fetchone()
            if not row:
                return home(
                    request,
                    link_error="Сохраните резюме один раз в разделе профиля ниже.",
                    ref=ref,
                    edit_profile=True,
                )
            facts = row[0]
            try:
                title, text = await read_vacancy_link(ref.strip())
            except ValueError as exc:
                return home(request, link_error=str(exc), ref=ref)
            language = "auto"
        if source == "telegram":
            try:
                text = telegram_message(text)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        if source == "rvc" and not rvc_link(ref):
            raise HTTPException(422, "Укажите ссылку на карточку app.rvc.global.")
    if not text.strip():
        raise HTTPException(422, "Нужно описание вакансии.")
    lines = fact_lines(facts)
    try:
        state = await workflow.ainvoke(
            vacancy_evals.benchmark_input(mode)
            if benchmark
            else {
                "text": text.strip(),
                "facts": {f"F{i}": v for i, v in enumerate(lines, 1)},
                "mode": mode,
                "language": language,
            }
        )
    except ValueError as exc:
        logging.getLogger(__name__).warning(
            "Vacancy validation failed: %s", type(exc).__name__
        )
        if source == "link":
            return home(
                request,
                ref=ref,
                link_error="Модель не смогла подтвердить требования цитатами или определить язык. Повторите запуск.",
            )
        raise HTTPException(
            422,
            "Проверьте язык отклика и текст требований: результат анализа не прошёл проверку.",
        ) from exc
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Vacancy analysis failed: %s", type(exc).__name__
        )
        if source == "link":
            return home(
                request,
                ref=ref,
                link_error="Анализ прервался. Проверьте подключение к моделям и Qdrant и повторите запуск.",
            )
        raise HTTPException(
            502, "Не удалось завершить анализ. Проверьте доступность моделей и Qdrant."
        ) from exc
    key = str(uuid4())
    report = {
        **state,
        "eval_result": vacancy_evals.grade(state["draft"]["matches"])
        if benchmark
        else None,
        "id": key,
        "source": source,
        "ref": ref,
        "title": title.strip() or text.strip().splitlines()[0][:100],
    }
    with closing(storage.connect()) as db, db:
        db.execute(
            "INSERT INTO vacancy_reports(id,title,report) VALUES(?,?,?)",
            (key, report["title"], json.dumps(report, ensure_ascii=False)),
        )
    return RedirectResponse(f"/vacancies/{key}", status_code=303)


def get(key):
    with closing(storage.connect()) as db:
        row = db.execute(
            "SELECT report,approved FROM vacancy_reports WHERE id=?", (key,)
        ).fetchone()
    if row is None:
        raise HTTPException(404)
    return {**json.loads(row[0]), "approved": bool(row[1])}


@router.get("/{key}")
def report(request: Request, key: str):
    return templates.TemplateResponse(
        request=request, name="vacancy_report.html", context={"s": get(key)}
    )


@router.post("/{key}/approve")
def approve(key: str):
    if get(key)["issues"]:
        raise HTTPException(
            409, "Сначала исправьте факты или текст вакансии и запустите новую версию."
        )
    with closing(storage.connect()) as db, db:
        db.execute("UPDATE vacancy_reports SET approved=1 WHERE id=?", (key,))
    return RedirectResponse(f"/vacancies/{key}", status_code=303)


@router.get("/{key}/export/{kind}")
def download(key: str, kind: Literal["resume", "letter"]):
    s = get(key)
    if not s["approved"]:
        raise HTTPException(409, "Подтвердите версию комплекта в отчёте.")
    return PlainTextResponse(
        s["draft"][kind] + "\n",
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{kind}.md"'},
    )
