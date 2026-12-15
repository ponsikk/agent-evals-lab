"""On-demand paired experiments, isolated from production reports and human labels."""

import asyncio
import json
import logging
from collections import Counter, defaultdict
from contextlib import closing
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Form, HTTPException, Request
from fastapi.responses import PlainTextResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from . import activity, storage, vacancy_activity as trace, vacancy_experiment as experiment
from . import vacancy_facts, vacancy_flow as flow, vacancy_metrics as metrics, vacancy_versions as versions
from .models import ready
from .observability import invoke_graph

BASE = "/vacancies/lab"
router = APIRouter(prefix=BASE)
templates = Jinja2Templates(directory="lab/templates")
running = {}
STATES = {
    "running": "Выполняется", "failed": "Ошибка", "interrupted": "Прервано", "stopped": "Остановлено",
    "rejected": "Не прошла проверку", "eligible": "Готова к проверке писем",
    "released": "Опубликована", "pilot": "Пробный замер",
}


def find_case(db, key):
    item = next((case for case in versions.dataset(db) if case["id"] == key), None)
    if not item:
        raise HTTPException(404, "Пример не найден.")
    return item


def fetch_run(db, key):
    row = db.execute("SELECT base,candidate,choice,dataset,state,result FROM vl_runs WHERE id=?", (key,)).fetchone()
    if not row:
        raise HTTPException(404, "Эксперимент не найден.")
    return dict(id=key, base=row[0], candidate=row[1], choice=row[2], dataset=row[3], state=row[4],
                result=json.loads(row[5]))


def history(db):
    groups = defaultdict(list)
    for raw, in db.execute("SELECT report FROM vacancy_reports"):
        r = json.loads(raw)
        if (r.get("mode") != "live" or r.get("benchmark") or r.get("eval_result")
                or r.get("experiment") or r.get("previous_report") or not r.get("text")):
            continue
        _, key = versions.identity(r)
        groups[key].append(r)
    stats = {}
    for key, reports in groups.items():
        decisions = defaultdict(set)
        for r in reports:
            for match in r["draft"]["matches"]:
                i = match["index"]
                if 1 <= i <= len(r["criteria"]):
                    decisions[r["criteria"][i-1]].add(match["status"])
        stats[key] = dict(reports=len(reports), disputed=[q for q, statuses in decisions.items() if len(statuses) > 1],
                          plans=len({tuple(r["criteria"]) for r in reports}),
                          repeated=sum(n > 1 for n in Counter(
                              q for r in reports for q in set(r["criteria"])
                          ).values()))
    return stats


def choices(db, base, config, fingerprint):
    attempted = {row[0] for row in db.execute(
        "SELECT choice FROM vl_runs WHERE base=? AND dataset=? AND state IN ('rejected','eligible','released')",
        (base, fingerprint),
    )}
    return {key: value for key, value in experiment.CHANGES.items()
            if key not in config["changes"] and key not in attempted}


@router.get("")
def dashboard(request: Request):
    with closing(storage.connect()) as db, db:
        base, config = versions.active(db)
        cases = versions.dataset(db)
        hist = history(db)
        for c in cases:
            c["stats"] = hist.get(c["id"], {"reports": 1, "disputed": []})
            if c["gold"] and c["split"] != "test" and not c["plan"].get("added"):
                c["score"] = metrics.score(c["report"], c["gold"])
        runs = list(db.execute("SELECT id,choice,state,created FROM vl_runs ORDER BY rowid DESC LIMIT 40"))
        releases = [(key, json.loads(raw)) for key, raw in db.execute(
            "SELECT id,config FROM vl_versions WHERE released=1 ORDER BY rowid DESC")]
        available = choices(db, base, config, versions.fingerprint(cases))
    counts = metrics.sample_counts(cases)
    return templates.TemplateResponse(request=request, name="vacancy_lab.html", context={
        "cases": cases, "counts": counts, "versions": releases, "base": base, "config": config,
        "runs": runs, "states": STATES, "available": available, "ready": ready(),
        "enough": min(counts.values()) >= metrics.MIN_CASES, "minimum": metrics.MIN_CASES,
        "reviewed": sum(bool(c["gold"]) for c in cases), "size": sum(len(c["report"]["criteria"]) for c in cases),
        "disputes": sum(len(c["stats"]["disputed"]) for c in cases if c["split"] != "test"),
        "profiles": len({versions.digest(c["report"]["facts"]) for c in cases}),
    })


@router.get("/history/codex", response_class=PlainTextResponse)
def history_task():
    with closing(storage.connect()) as db:
        hist = history(db)
        cases = [c for c in versions.dataset(db) if c["split"] != "test"]
    groups = defaultdict(list)
    observed = changes = 0
    for case in cases:
        stats = hist[case["id"]]
        observed += stats["repeated"]
        changes += len(stats["disputed"])
        if stats["plans"] > 1:
            groups["Извлечение требований · lab/vacancy_flow.py"].append(
                f"{case['id'][:12]} · вариантов перечня требований {stats['plans']}"
            )
        if stats["disputed"]:
            groups["Разные статусы · lab/vacancy_atoms.py и lab/vacancy_flow.py"].append(
                f"{case['id'][:12]} · спорных требований {len(stats['disputed'])}"
            )
    lines = ["# Проверка стабильности агента вакансий", "",
             f"В train и dev из {observed} повторяющихся требований у {changes} менялся статус.",
             "История объединяет разные версии. Это сигналы для проверки, а не эталонные ошибки.", ""]
    for name, examples in groups.items():
        lines.extend([f"## {name}", *[f"- {e}" for e in examples[:5]], ""])
    lines.append("Сверь источники по ID примеров в лаборатории. Зафиксируй одинаковые входы и версию. "
                 "Воспроизведи расхождения на обезличенном тесте. Снизь долю нестабильных оценок на dev "
                 "при сохранении полноты и точности, без новых домыслов и роста затрат. Приведи замеры "
                 "до и после. Не меняй эталоны. Не используй test для настройки.")
    return "\n".join(lines)


@router.get("/cases/{key}")
def label_page(request: Request, key: str):
    with closing(storage.connect()) as db:
        case = find_case(db, key)
        stats = history(db).get(key, {})
    report = case["report"]
    hints = {m["index"]: m for m in report["draft"]["matches"]}
    return templates.TemplateResponse(request=request, name="vacancy_label.html", context={
        "case": case, "r": report, "hints": hints, "stats": stats,
    })


@router.post("/cases/{key}")
async def label(request: Request, key: str):
    form = await request.form()
    with closing(storage.connect()) as db, db:
        case = find_case(db, key)
        if form.get("reviewed") != "yes":
            raise HTTPException(422, "Нужно проверить требования и источники.")
        r = case["report"]
        try:
            rows = [(form.get(f"s{i}"), form.getlist(f"f{i}")) for i in range(1, len(r["criteria"])+1)]
            gold = metrics.validate_gold(r, rows)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        if str(case["revision"]) != form.get("revision"):
            raise HTTPException(409, "Разметка изменилась. Обновите страницу.")
        if gold != case["gold"]:
            changed = db.execute("UPDATE vl_cases SET gold=?,revision=revision+1 WHERE id=? AND revision=?",
                                 (versions.encode(gold), key, case["revision"]))
            if changed.rowcount != 1:
                raise HTTPException(409, "Разметка уже изменилась.")
    return RedirectResponse(BASE + "#cases", status_code=303)


def evaluate(db, version, case, state):
    cache_key = versions.digest([version, case["id"], case["gold"], state["criteria"],
                                 state.get("criterion_sub_checks"), state["ranked"], state["draft"],
                                 state["issues"], state.get("review_failed")])
    row = db.execute("SELECT score FROM vl_cache WHERE key=?", (cache_key,)).fetchone()
    if row:
        return json.loads(row[0])
    result = metrics.score(state, case["gold"])
    db.execute("INSERT OR IGNORE INTO vl_cache VALUES(?,?)", (cache_key, versions.encode(result)))
    return result


async def run_arm(case, version, config, meter, frozen=None):
    report = case["report"]
    inputs = {k: report[k] for k in experiment.PINNED_FIELDS if k in report}
    # Legacy reports predate atomic checks. Keep their frozen criteria and run
    # the current atomic writer on a conservative decomposition.
    if not inputs.get("criterion_sub_checks"):
        inputs["criterion_sub_checks"] = [flow.planned_checks(q, []) for q in inputs["criteria"]]
    if not inputs.get("fact_snapshot"):
        with closing(storage.connect()) as db, db:
            facts = inputs["facts"]
            inputs["fact_snapshot"] = vacancy_facts.snapshot(db, [facts[f"F{i+1}"] for i in range(len(facts))])
    meter.check()
    start = len(meter.calls)
    cache, reused = frozen or ({}, 0)
    state = await invoke_graph(flow.workflow, {
        **inputs, **cache, "fixed_requirements": True, "agent_changes": config["changes"], "agent_version": version,
    }, name="vacancy-evaluation", run_id=str(uuid4()))
    meter.check()
    if meter.lost_requests:
        raise trace.ExperimentStopped("Неизвестна стоимость запроса после обрыва связи.")
    calls = meter.calls[start:]
    total, search, first = experiment.analysis_cost(calls, reused)
    if not total or not first or not any(schema == "Audit" for schema, _ in calls):
        raise trace.ExperimentStopped("Нет полного измерения анализа и ревью.")
    with closing(storage.connect()) as db, db:
        score = evaluate(db, version, case, state)
    score.update(tokens=total, first=first, search=search, charged=total-reused,
                 letter=state["draft"]["letter"], resume=state["draft"]["resume"],
                 edits=[m["proposal"] for m in state["draft"]["matches"] if m.get("proposal")])
    return score, ({k: state[k] for k in ("ranked", "retrieval", "search_attempts") if k in state}, search)


def save_progress(key, data, meter, state="running"):
    data["used"] = meter.used
    data["calls"] = dict(Counter(name for name, _ in meter.calls))
    with closing(storage.connect()) as db, db:
        db.execute("UPDATE vl_runs SET result=?,state=? WHERE id=? AND state='running'",
                   (versions.encode(data), state, key))


async def execute(key, cases, configs, data, meter):
    final = "interrupted"
    try:
        with trace.observe(key, meter):
            for split in metrics.SPLITS:
                if split == "test" and data["pilot"]:
                    break
                batch = [c for c in cases if c["split"] == split and c["gold"]]
                if not batch:
                    continue
                data["split"] = split
                for case in batch:
                    for repeat in range(data["repeats"]):
                        pair = dict(case=case["id"], vacancy=case["vacancy"], repeat=repeat+1, split=split)
                        frozen = None
                        for name in (("base", "candidate") if repeat % 2 == 0 else ("candidate", "base")):
                            version, config = configs[name]
                            score, pool = await run_arm(case, version, config, meter, frozen)
                            if data["choice"] != "single_search":
                                frozen = pool
                            pair[name] = score
                        data["pairs"].append(pair)
                        save_progress(key, data, meter)
                pairs = [p for p in data["pairs"] if p["split"] == split]
                result = metrics.compare(pairs)
                data["scores"][split] = result
                save_progress(key, data, meter)
                if result["failures"] and not data["pilot"]:
                    final = "rejected"
                    break
            else:
                final = "eligible"
            if data["pilot"]:
                final = "pilot"
    except trace.ExperimentStopped as exc:
        data["error"] = str(exc)
        final = "stopped"
    except Exception as exc:
        logging.getLogger(__name__).warning("Lab run %s failed: %s", key, type(exc).__name__)
        data["error"] = f"Ошибка {type(exc).__name__}. Неполный замер не допускает публикацию."
        final = "failed"
    finally:
        save_progress(key, data, meter, final)
        running.pop(key, None)
        activity.emit(key, "Лаборатория", STATES[final], "done" if final in ("pilot", "eligible", "rejected") else "failed")


@router.post("/run")
async def start(background: BackgroundTasks, choice: Annotated[str, Form()] = "next",
                repeats: Annotated[int, Form(ge=2, le=5)] = 2,
                budget: Annotated[int, Form(ge=1000, le=5000000)] = 500000):
    if not ready():
        raise HTTPException(409, "Нужны настроенные модели.")
    key = str(uuid4())
    with closing(storage.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM vl_runs WHERE state='running'").fetchone():
            raise HTTPException(409, "Дождитесь текущей серии или остановите её.")
        cases = versions.dataset(db)
        counts = metrics.sample_counts(cases)
        if not counts["train"]:
            raise HTTPException(409, "Разметьте хотя бы одну вакансию train.")
        fingerprint = versions.fingerprint(cases)
        base, config = versions.active(db)
        available = choices(db, base, config, fingerprint)
        if choice == "next":
            choice = next(iter(available), "")
        if choice not in available:
            raise HTTPException(422, "Выберите непроверенную настройку.")
        candidate, modified = versions.version(db, [*config["changes"], choice])
        pilot = min(counts.values()) < metrics.MIN_CASES
        data = dict(pilot=pilot, repeats=repeats, budget=budget, pairs=[], scores={}, used=0, choice=choice,
                    total=repeats * sum(bool(c["gold"]) and not (pilot and c["split"] == "test") for c in cases))
        db.execute("INSERT INTO vl_runs(id,base,candidate,choice,dataset,state,result) VALUES(?,?,?,?,?,?,?)",
                   (key, base, candidate, choice, fingerprint, "running", versions.encode(data)))
    activity.begin(key, "Сравнение версий агента", kind="lab")
    meter = running[key] = trace.Budget(budget, require_known_cost=True)
    background.add_task(execute, key, cases, {"base": (base, config), "candidate": (candidate, modified)}, data, meter)
    return RedirectResponse(f"{BASE}/runs/{key}", status_code=303)


@router.get("/runs/{key}")
def view_run(request: Request, key: str):
    with closing(storage.connect()) as db:
        run = fetch_run(db, key)
    return templates.TemplateResponse(request=request, name="vacancy_lab_run.html",
                                      context={"run": run, "states": STATES, "changes": experiment.CHANGES})


@router.post("/runs/{key}/stop")
async def stop(key: str):
    if meter := running.get(key):
        meter.stopped = True
    return RedirectResponse(f"{BASE}/runs/{key}", status_code=303)


@router.get("/runs/{key}/codex", response_class=PlainTextResponse)
def task(key: str):
    with closing(storage.connect()) as db:
        return metrics.codex_task(fetch_run(db, key))


@router.post("/runs/{key}/publish")
def publish(key: str, checked: Annotated[str, Form()] = ""):
    with closing(storage.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        run = fetch_run(db, key)
        if run["state"] != "eligible" or checked != "yes" or run["result"]["pilot"]:
            raise HTTPException(409, "Нужны успешная проверка и подтверждение содержания откликов.")
        if run["base"] != versions.active(db)[0] or versions.fingerprint(versions.dataset(db)) != run["dataset"]:
            raise HTTPException(409, "Базовая версия или разметка изменилась. Повторите замер.")
        for split in metrics.SPLITS:
            pairs = [p for p in run["result"]["pairs"] if p["split"] == split]
            if not pairs or metrics.compare(pairs)["failures"]:
                raise HTTPException(409, "Не пройдены проверки набора.")
        db.execute("UPDATE vl_versions SET active=0 WHERE active=1")
        db.execute("UPDATE vl_versions SET active=1,released=1 WHERE id=?", (run["candidate"],))
        db.execute("UPDATE vl_runs SET state='released' WHERE id=?", (key,))
    return RedirectResponse(BASE, status_code=303)


@router.post("/versions/{key}/activate")
def activate(key: str):
    with closing(storage.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT config FROM vl_versions WHERE id=? AND released=1", (key,)).fetchone()
        if not row or json.loads(row[0])["runtime"] != versions.runtime():
            raise HTTPException(409, "Можно вернуть только опубликованную версию текущей сборки.")
        db.execute("UPDATE vl_versions SET active=0 WHERE active=1")
        db.execute("UPDATE vl_versions SET active=1 WHERE id=?", (key,))
    return RedirectResponse(BASE, status_code=303)
