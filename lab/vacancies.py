import asyncio
import json
import logging
import os
import re
from contextlib import closing
from typing import Annotated, Literal
from urllib.parse import urlencode
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from . import activity, storage, vacancy_activity, vacancy_evals, vacancy_facts
from .vacancy_flow import DEMO_FACTS, DEMO_JOB, invalid_evidence_matches, workflow
from .vacancy_improvement import NO_FINDINGS, TITLE as IMPROVEMENT_TITLE, diagnose
from .vacancy_links import read_vacancy_link
from .vacancy_sources import rvc_link, rvc_search, telegram_message
from .vacancy_word import LIMIT, apply_edits, open_document

router = APIRouter(prefix="/vacancies")
templates = Jinja2Templates(directory="lab/templates")


def init():
    with closing(storage.connect()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS vacancy_profile (
            id INTEGER PRIMARY KEY CHECK (id=1), facts TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS vacancy_template (
            id INTEGER PRIMARY KEY CHECK (id=1), document BLOB NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS vacancy_reports (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, report TEXT NOT NULL, approved INTEGER NOT NULL DEFAULT 0)""")
        vacancy_facts.init(db)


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
            "pending": activity.unfinished(include_errors=True, kind="vacancy"),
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
    lines = fact_lines(facts)
    cleaned = "\n".join(lines)
    with closing(storage.connect()) as db, db:
        vacancy_facts.snapshot(db, lines)
        db.execute(
            """INSERT INTO vacancy_profile(id,facts) VALUES(1,?)
                      ON CONFLICT(id) DO UPDATE SET facts=excluded.facts""",
            (cleaned,),
        )
    return RedirectResponse("/vacancies#analyze", status_code=303)


@router.get("")
def index(request: Request, ref: str = "", title: str = ""):
    return home(request, ref=ref[:2000], title=title[:200])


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
    background: BackgroundTasks,
    mode: Annotated[Literal["demo", "live"], Form()],
    watch: Annotated[bool, Form()] = False,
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
    action = None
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
            if watch:
                lines = fact_lines(facts)
                key = str(uuid4())
                activity.begin(
                    key, "Разбор вакансии по ссылке", kind="vacancy",
                    message="Ссылка принята · создан журнал проверки",
                )
                background.add_task(background_link, key, ref.strip(), lines)
                # The retry input remains in the browser and is omitted from the event feed.
                fragment = urlencode({"ref": ref.strip()})
                return RedirectResponse(
                    f"/vacancies/activity/{key}#{fragment}", status_code=303
                )
            try:
                title, text, action = await read_vacancy_link(
                    ref.strip(), include_action=True
                )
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
        return await analyze_and_save(
            str(uuid4()), text, lines, mode, language, title, source, ref, action, benchmark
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


async def background_link(key, ref, lines):
    with vacancy_activity.observe(key):
        try:
            vacancy_activity.emit("SQLite", "Загружен снимок профиля", **{"фактов": len(lines)})
            vacancy_activity.emit("HTTP", "Загружаем описание по ссылке")
            try:
                title, text, action = await read_vacancy_link(ref, include_action=True)
            except ValueError as exc:
                activity.emit(key, "Источник вакансии", str(exc), "failed")
                return
            vacancy_activity.emit(
                "Парсер вакансии", "Описание готово для анализа",
                **{"название": title, "символов": len(text)},
            )
            await analyze_and_save(key, text, lines, "live", "auto", title, "link", ref, action)
        except asyncio.CancelledError:
            activity.emit(key, "Десктоп", "Проверка остановлена при закрытии окна", "cancelled")
            raise
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Vacancy analysis %s failed: %s", key, type(exc).__name__
            )
            activity.emit(
                key, "Стенд", "Проверка завершилась ошибкой. Проверьте события выше.",
                "failed", details=vacancy_activity.failure(exc),
            )
        else:
            activity.emit(key, "SQLite", "Отчёт сохранён", "done")


@router.get("/activity/{key}")
def show_activity(request: Request, key: str):
    if activity.status(key, kind="vacancy") is None:
        raise HTTPException(404)
    return templates.TemplateResponse(
        request=request, name="activity.html", context={"key": key, "vacancy": True}
    )


async def analyze_and_save(key, text, lines, mode, language, title, source, ref, action, benchmark=False):
    inputs = (
        vacancy_evals.benchmark_input(mode)
        if benchmark
        else {
            "text": text.strip(),
            "facts": {f"F{i}": v for i, v in enumerate(lines, 1)},
            "mode": mode,
            "language": language,
        }
    )
    if mode == "live" and not benchmark:
        with closing(storage.connect()) as db, db:
            inputs["fact_snapshot"] = vacancy_facts.snapshot(db, lines)
        vacancy_activity.emit(
            "SQLite", "Зафиксирована версия фактов", версия=inputs["fact_snapshot"]
        )
    state = await workflow.ainvoke(inputs)
    report = {
        **state,
        "eval_result": vacancy_evals.grade(state["draft"]["matches"])
        if benchmark
        else None,
        "id": key,
        "source": source,
        "ref": ref,
        "application_action": action,
        "title": title.strip() or text.strip().splitlines()[0][:100],
    }
    vacancy_activity.emit(
        "SQLite", "Сохраняем отчёт и результат проверки",
        **{"экспорт_доступен_после_подтверждения": not report["issues"]},
    )
    return persist_report(report)


def persist_report(report):
    key = report["id"]
    with closing(storage.connect()) as db, db:
        db.execute(
            "INSERT INTO vacancy_reports(id,title,report) VALUES(?,?,?)",
            (key, report["title"], json.dumps(report, ensure_ascii=False)),
        )
    return RedirectResponse(f"/vacancies/{key}", status_code=303)


def report_exists(key):
    with closing(storage.connect()) as db:
        return db.execute("SELECT 1 FROM vacancy_reports WHERE id=?", (key,)).fetchone() is not None


def get(key):
    with closing(storage.connect()) as db:
        row = db.execute(
            "SELECT report,approved FROM vacancy_reports WHERE id=?", (key,)
        ).fetchone()
    if row is None:
        raise HTTPException(404)
    saved = json.loads(row[0])
    if all(key in saved for key in ("criteria", "ranked", "facts")):
        invalid_evidence_matches_for_report = set(invalid_evidence_matches(saved))
        obsolete = {
            f"Недействительная ссылка на опыт для требования {i}."
            for i in range(1, len(saved["criteria"]) + 1)
            if i not in invalid_evidence_matches_for_report
        }
        saved["issues"] = [issue for issue in saved["issues"] if issue not in obsolete]
    return {**saved, "approved": bool(row[1])}


@router.post("/template")
async def save_template(document: Annotated[UploadFile, File()]):
    data = await document.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise HTTPException(422, "Размер шаблона должен быть до 3 МБ.")
    try:
        open_document(data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    with closing(storage.connect()) as db, db:
        db.execute(
            "INSERT INTO vacancy_template VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET document=excluded.document",
            (data,),
        )
    return RedirectResponse("/vacancies", status_code=303)


@router.get("/{key}/word")
def download_word(key: str):
    report = get(key)
    if report.get("needs_resume_update") is False:
        raise HTTPException(
            409, "Для этой вакансии достаточно сопроводительного письма."
        )
    if not report["approved"] or report["issues"]:
        raise HTTPException(409, "Сначала подтвердите проверенную версию.")
    with closing(storage.connect()) as db:
        row = db.execute("SELECT document FROM vacancy_template WHERE id=1").fetchone()
    if not row:
        raise HTTPException(409, "Загрузите шаблон DOCX в настройках профиля.")
    try:
        document, count = apply_edits(row[0], report)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return Response(
        document,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": 'attachment; filename="resume.docx"',
            "X-Applied-Edits": str(count),
        },
    )


@router.get("/{key}")
def report(request: Request, key: str):
    saved = get(key)
    return templates.TemplateResponse(
        request=request, name="vacancy_report.html",
        context={
            "s": saved, "has_activity": activity.status(key, kind="vacancy") is not None,
            "improvement_title": IMPROVEMENT_TITLE, "improvements": diagnose(saved),
            "no_improvements": NO_FINDINGS,
        },
    )


@router.post("/{key}/revise")
async def revise_report(key: str):
    original = get(key)
    if (
        original["mode"] != "live"
        or not original["issues"]
        or not original.get("ranked")
    ):
        raise HTTPException(409, "Этот отчёт не требует автоматической доработки.")
    retry_key = str(uuid4())
    activity.begin(
        retry_key, original["title"], kind="vacancy",
        message="Повторное ревью · загружен сохранённый черновик",
    )
    try:
        with vacancy_activity.observe(retry_key):
            updated = await workflow.ainvoke(
                {
                    **original,
                    "resume_review": True,
                    "review_history": [],
                    "execution_steps": [],
                    "revision_stopped": False,
                    "revision_stop_reason": "",
                }
            )
            report = {**original, **updated, "id": retry_key, "previous_report": key}
            if original.get("eval_result"):
                report["eval_result"] = vacancy_evals.grade(updated["draft"]["matches"])
            report.pop("approved", None)
            response = persist_report(report)
    except asyncio.CancelledError:
        activity.emit(retry_key, "Десктоп", "Повторное ревью остановлено", "cancelled")
        raise
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Vacancy re-review failed: %s", type(exc).__name__
        )
        activity.emit(retry_key, "Стенд", "Повторное ревью завершилось ошибкой", "failed",
                      details=vacancy_activity.failure(exc))
        raise HTTPException(
            502, "Не удалось завершить доработку. Исходный отчёт доступен."
        ) from exc
    activity.emit(retry_key, "SQLite", "Отчёт сохранён", "done")
    return response


@router.post("/{key}/improvement")
def export_improvement(key: str, feedback: Annotated[str, Form(max_length=2000)] = ""):
    report = get(key)
    calls = []
    input_tokens = output_tokens = 0
    usage_available = False
    for _, payload in activity.events_after(key, 0):
        event = json.loads(payload)
        details = event.get("details", {})
        if event["message"] == "Запрашиваем модель":
            calls.append(
                f"- {event['actor']} / {details.get('схема', 'схема не сохранена')} / "
                f"промпт {details.get('версия_промпта', 'не сохранён')}"
            )
        if event["message"] == "Расход токенов":
            input_tokens += details.get("входные_токены") or 0
            output_tokens += details.get("выходные_токены") or 0
            usage_available = True

    recommendations = [
        line
        for task in diagnose(report)
        for line in (
            f"### {task.title}", "", *[f"- {item}" for item in task.observations], "",
            task.change, "", "#### Регрессионная проверка", "", task.regression, "",
        )
    ]
    body = [
        f"# Задача для Codex — {report['title']}",
        f"Прогон: {key}. Снимок фактов: {report.get('fact_snapshot', 'не зафиксирован')}.",
        "",
        "## Наблюдение пользователя",
        feedback.strip() or "Пользователь не добавил наблюдение.",
        "",
        f"## {IMPROVEMENT_TITLE}",
        "",
        *(recommendations or [NO_FINDINGS]),
        "",
        "## Замечания ревью",
        *([f"- {issue}" for issue in report["issues"]] or ["Открытых замечаний нет."]),
        "",
        "## Оценки и ID доказательств",
        *[
            f"- Требование {match['index']}: {match['status']}, факты: "
            + (", ".join(match["facts"]) or "отсутствуют")
            for match in report["draft"]["matches"]
        ],
        "",
        "## Прогон",
        *(calls or ["Вызовы моделей не зафиксированы в журнале."]),
        f"Токены по журналу: вход {input_tokens}, выход {output_tokens}."
        if usage_available else "Данные о токенах отсутствуют.",
        "",
        "## Порядок доработки",
        "Сначала зафиксируй ожидаемое поведение через OpenSpec и обезличенный регрессионный тест. "
        "Затем сравни текущую и предлагаемую реализации на одинаковых входных данных.",
    ]
    return PlainTextResponse(
        "\n".join(body) + "\n",
        media_type="text/markdown",
        headers={"Content-Disposition": 'attachment; filename="codex-review.md"'},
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
    if kind == "resume" and s.get("needs_resume_update") is False:
        raise HTTPException(
            409, "Для этой вакансии достаточно сопроводительного письма."
        )
    return PlainTextResponse(
        s["draft"][kind] + "\n",
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{kind}.md"'},
    )
