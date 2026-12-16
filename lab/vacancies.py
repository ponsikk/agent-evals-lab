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

from . import activity, storage, vacancy_activity, vacancy_evals, vacancy_experiment, vacancy_facts
from . import vacancy_versions as versions
from .models import ready
from .observability import invoke_graph
from .vacancy_flow import DEMO_FACTS, DEMO_JOB, invalid_evidence_matches, workflow
from .vacancy_improvement import (
    NO_FINDINGS, TITLE as IMPROVEMENT_TITLE, build_prompt, diagnose, recover_trial_losses,
)
from .vacancy_links import read_vacancy_link
from .vacancy_sources import rvc_link, rvc_search, telegram_message
from .vacancy_word import LIMIT, apply_edits, open_document

router = APIRouter(prefix="/vacancies")
templates = Jinja2Templates(directory="lab/templates")
active_series: dict[str, tuple[str, vacancy_activity.Budget]] = {}


def init():
    with closing(storage.connect()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS vacancy_profile (
            id INTEGER PRIMARY KEY CHECK (id=1), facts TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS vacancy_template (
            id INTEGER PRIMARY KEY CHECK (id=1), document BLOB NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS vacancy_reports (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, report TEXT NOT NULL, approved INTEGER NOT NULL DEFAULT 0)""")
        vacancy_facts.init(db)
        versions.init(db)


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
    key = str(uuid4())
    activity.begin(key, title or "Анализ вакансии", kind="vacancy", message="Создан журнал проверки")
    try:
        with vacancy_activity.observe(key):
            response = await analyze_and_save(
                key, text, lines, mode, language, title, source, ref, action, benchmark
            )
    except asyncio.CancelledError:
        activity.emit(key, "Десктоп", "Проверка остановлена", "cancelled")
        raise
    except ValueError as exc:
        activity.emit(key, "Стенд", "Анализ не прошёл проверку", "failed", details=vacancy_activity.failure(exc))
        if "text/html" in request.headers.get("accept", ""):
            return RedirectResponse(f"/vacancies/activity/{key}", status_code=303)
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
        details = vacancy_activity.failure(exc)
        denial = vacancy_activity.access_message(details) if "отказ_доступа" in details else None
        activity.emit(key, "Стенд", denial or "Ошибка анализа", "failed", details=details)
        if "text/html" in request.headers.get("accept", ""):
            return RedirectResponse(f"/vacancies/activity/{key}", status_code=303)
        logging.getLogger(__name__).warning(
            "Vacancy analysis failed: %s", type(exc).__name__
        )
        if source == "link":
            return home(
                request,
                ref=ref,
                link_error=denial or "Анализ прервался. Проверьте подключение к моделям и Qdrant и повторите запуск.",
            )
        raise HTTPException(
            502, denial or "Не удалось завершить анализ. Проверьте доступность моделей и Qdrant."
        ) from exc
    activity.emit(key, "SQLite", "Отчёт сохранён", "done")
    return response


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
            details = vacancy_activity.failure(exc)
            message = (vacancy_activity.access_message(details) if "отказ_доступа" in details
                       else "Проверка завершилась ошибкой. Проверьте события выше.")
            activity.emit(key, "Стенд", message, "failed", details=details)
        else:
            activity.emit(key, "SQLite", "Отчёт сохранён", "done")


@router.get("/activity/{key}")
def show_activity(request: Request, key: str):
    status = activity.status(key, kind="vacancy")
    if status is None:
        raise HTTPException(404)
    return templates.TemplateResponse(
        request=request, name="activity.html",
        context={"key": key, "vacancy": True, "run_status": status, "series": active_series.get(key)},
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
    version_fields = {}
    if mode == "live" and not benchmark:
        with closing(storage.connect()) as db, db:
            inputs["fact_snapshot"] = vacancy_facts.snapshot(db, lines)
            version_id, config = versions.active(db)
            version_fields = dict(agent_version=version_id, agent_changes=config["changes"])
            if config["changes"]:
                inputs.update(version_fields)
        vacancy_activity.emit("Агент", "Загружена конфигурация", версия=version_id, настройки=config["changes"])
        vacancy_activity.emit(
            "SQLite", "Зафиксирована версия фактов", версия=inputs["fact_snapshot"]
        )
    state = await invoke_graph(workflow, inputs, name="vacancy", run_id=key)
    report = {
        **state, **version_fields,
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
    history_title = "Самоулучшение · " + report["title"] if report.get("experiment") else report["title"]
    with closing(storage.connect()) as db, db:
        db.execute(
            "INSERT INTO vacancy_reports(id,title,report) VALUES(?,?,?)",
            (key, history_title, json.dumps(report, ensure_ascii=False)),
        )
        versions.register(db, report)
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


def load_run_events(key):
    events = []
    cursor = 0
    while batch := activity.events_after(key, cursor):
        events.extend(json.loads(payload) for _, payload in batch)
        cursor = batch[-1][0]
    return events


def needs_trial_history(report):
    series = report.get("experiment")
    return series and (
        "best_search_tokens" not in series or "baseline_stages" not in series
        or any("losses" not in trial for trial in series["trials"])
    )


def restore_trial_history(report, events):
    # Only enrich the displayed copy. Preserve historical decisions and token counts.
    if not needs_trial_history(report):
        return
    baseline = report
    if report["experiment"]["best_round"]:
        parent = report.get("previous_report")
        if not parent or not report_exists(parent):
            return
        baseline = get(parent)
    history = list(events)
    previous = report["experiment"].get("resumed_from")
    seen = {report["id"]}
    while previous and previous not in seen and report_exists(previous):
        seen.add(previous)
        history[:0] = load_run_events(previous)
        previous = get(previous).get("experiment", {}).get("resumed_from")
    series = report["experiment"]
    if ("best_search_tokens" not in series or "baseline_stages" not in series) and report.get("previous_report"):
        vacancy_experiment.restore_costs(series, load_run_events(report["previous_report"]), history)
    if any("losses" not in trial for trial in series["trials"]):
        recover_trial_losses(report, baseline, history)


def continuation(key):
    with closing(storage.connect()) as db:
        row = db.execute(
            "SELECT id FROM vacancy_reports WHERE json_extract(report, '$.experiment.resumed_from')=? LIMIT 1",
            (key,),
        ).fetchone()
    return row[0] if row else None


@router.get("/{key}")
def report(request: Request, key: str):
    saved = get(key)
    resumable = vacancy_experiment.can_resume(saved)
    needs_events = saved.get("review_failed") or saved.get("search_attempts", 0) >= 2
    events = load_run_events(key) if needs_events or needs_trial_history(saved) else ()
    restore_trial_history(saved, events)
    return templates.TemplateResponse(
        request=request, name="vacancy_report.html",
        context={
            "s": saved, "has_activity": activity.status(key, kind="vacancy") is not None,
            "improvement_title": IMPROVEMENT_TITLE, "improvements": diagnose(saved, events),
            "no_improvements": NO_FINDINGS,
            "can_run": vacancy_experiment.can_run(saved) and ready(),
            "can_resume": resumable and ready(),
            "continuation": continuation(key) if resumable else None,
            "max_trials": vacancy_experiment.MAX_TRIALS,
            "default_budget": vacancy_experiment.DEFAULT_BUDGET,
        },
    )


@router.post("/{key}/experiment")
async def start_experiment(
    key: str,
    background: BackgroundTasks,
    resume: Annotated[bool, Form()] = False,
    trials: Annotated[int, Form(ge=1, le=vacancy_experiment.MAX_TRIALS)] = vacancy_experiment.MAX_TRIALS,
    budget: Annotated[int, Form(ge=1, le=1000000)] = vacancy_experiment.DEFAULT_BUDGET,
):
    original = get(key)
    checkpoint = None
    message = f"Самоулучшение · до {trials} попыток, порог {budget} токенов"
    meter = vacancy_activity.Budget(budget)
    if resume:
        if not vacancy_experiment.can_resume(original):
            raise HTTPException(409, "Продолжение этой серии недоступно.")
        if saved_id := continuation(key):
            return RedirectResponse(f"/vacancies/{saved_id}", status_code=303)
        checkpoint = original
        original = get(checkpoint["previous_report"])
        summary = checkpoint["experiment"]
        trials = summary["limit"]
        meter = vacancy_activity.Budget(summary["budget"], used=summary["used"])
        message = (
            f"Продолжение с попытки {len(summary['trials']) + 1} из {trials} · "
            f"учтено {meter.used} из {meter.limit} токенов"
        )
    if not ready() or not vacancy_experiment.can_run(original):
        raise HTTPException(409, "Нужен отчёт Live с требованиями, фактами и настроенными моделями.")
    for existing, (parent, _) in active_series.items():
        if parent == original["id"]:
            return RedirectResponse(f"/vacancies/activity/{existing}", status_code=303)
    run_id = str(uuid4())
    activity.begin(
        run_id, "Самоулучшение · " + original["title"], kind="vacancy",
        message=message,
    )
    active_series[run_id] = (original["id"], meter)
    background.add_task(background_experiment, run_id, original, trials, meter, checkpoint)
    return RedirectResponse(f"/vacancies/activity/{run_id}", status_code=303)


@router.post("/{key}/stop")
async def stop_experiment(key: str):
    if series := active_series.get(key):
        series[1].stopped = True
        activity.emit(key, "Оптимизатор", "Останавливаем серию после текущего запроса")
    elif activity.status(key, kind="vacancy") is None:
        raise HTTPException(404)
    return RedirectResponse(f"/vacancies/activity/{key}", status_code=303)


async def background_experiment(key, original, trials, meter, checkpoint):
    try:
        with vacancy_activity.observe(key, meter):
            events = load_run_events(original["id"])
            result = await vacancy_experiment.run(original, events, trials, meter, checkpoint=checkpoint)
            persist_report({**result, "id": key})
        summary = result["experiment"]
        activity.emit(key, "Оптимизатор", summary["stop"], "done", details=summary.get("error"))
    except asyncio.CancelledError:
        activity.emit(key, "Десктоп", "Серия остановлена", "cancelled")
        raise
    except Exception as exc:
        activity.emit(key, "Стенд", "Ошибка серии", "failed", details=vacancy_activity.failure(exc))
        logging.getLogger(__name__).warning("Experiment %s failed: %s", key, type(exc).__name__)
    finally:
        active_series.pop(key, None)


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
            updated = await invoke_graph(
                workflow,
                {
                    **original,
                    "resume_review": True,
                    "review_history": [],
                    "execution_steps": [],
                    "revision_stopped": False,
                    "revision_stop_reason": "",
                },
                name="vacancy-review", run_id=retry_key,
            )
            report = {**original, **updated, "id": retry_key, "previous_report": key}
            if original.get("eval_result"):
                report["eval_result"] = vacancy_evals.grade(updated["draft"]["matches"])
            report.pop("approved", None)
            report.pop("experiment", None)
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


def improvement_context(key, feedback):
    try:
        saved = get(key)
    except HTTPException as exc:
        if exc.status_code != 404:
            raise
        status = activity.status(key, kind="vacancy")
        if status is None:
            raise
        if status == "running":
            raise HTTPException(409, "Промпт появится после завершения проверки.") from exc
        saved = None

    events = load_run_events(key)
    if saved is not None:
        restore_trial_history(saved, events)
    tasks = diagnose(saved, events) if saved is not None else []
    return {
        "key": key, "saved": saved, "feedback": feedback,
        "prompt": build_prompt(key, saved, events, feedback, tasks=tasks),
    }


@router.get("/{key}/improvement")
def show_improvement(request: Request, key: str):
    return templates.TemplateResponse(
        request=request, name="vacancy_improvement.html", context=improvement_context(key, ""),
    )


@router.post("/{key}/improvement")
def export_improvement(
    request: Request,
    key: str,
    feedback: Annotated[str, Form(max_length=2000)] = "",
    action: Annotated[Literal["preview", "download"], Form()] = "download",
):
    context = improvement_context(key, feedback)
    if action == "preview":
        return templates.TemplateResponse(request=request, name="vacancy_improvement.html", context=context)
    filename = "codex-review.md"
    return PlainTextResponse(
        context["prompt"],
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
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
