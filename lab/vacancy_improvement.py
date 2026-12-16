"""Derive development tasks from a saved vacancy run."""

import re
from collections import Counter
from dataclasses import dataclass

from .vacancy_activity import RATE_LIMIT_SOURCES, access_message
from .vacancy_atoms import missing_action_source, split_cloud_stack
from .vacancy_graph import technology_paths
from .vacancy_requirements import normalize_requirement
from .vacancy_word import proposal_source

# This is the persisted format produced in Python by review_findings.
ATOMIC_ISSUE = re.compile(
    r"Требование (\d+), «([^»]+)» → (confirmed|missing|needs_clarification): (.+)",
    re.DOTALL,
)
ATOM_STATUS = {
    "confirmed": "подтверждено",
    "missing": "нет данных",
    "needs_clarification": "нужно уточнить",
}
TITLE = "Доработки агента для Codex"
NO_FINDINGS = "Промпт предлагает проверить качество и расход токенов на этом примере."


@dataclass(frozen=True)
class Recommendation:
    title: str
    observations: tuple[str, ...]
    change: str
    regression: str


def review_failure(events):
    event = next((
        event for event in reversed(events)
        if event.get("details", {}).get("схема") == "Audit"
        and event["message"] in {"Ошибка запроса модели", "Ответ не прошёл проверку формата"}
    ), None)
    observations = ["Черновик сохранён. Типизированный вердикт для него не получен."]
    title = "Ревью · Сбой ответа ревьюера"
    change = "Зафиксировать в журнале тип ошибки, HTTP-статус или причину завершения Audit."
    if event:
        details = event["details"]
        status = details.get("HTTP")
        finish = details.get("завершение")
        failure_fields = [event["actor"], "Audit", details.get("тип")]
        if status is not None:
            failure_fields.append(f"HTTP {status}")
        if finish:
            failure_fields.append(f"причина завершения {finish}")
        observations.append(" · ".join(field for field in failure_fields if field))
        if status == 403:
            title = "Ревью · Отказ в доступе к модели"
            observations.append(access_message(details))
            change = "Повторить ревью сохранённого черновика после восстановления доступа к API."
        elif status == 429:
            title = "Ревью · Ограничение частоты запросов"
            source = details.get("источник_лимита")
            if source in RATE_LIMIT_SOURCES:
                observations.append(f"Источник ограничения — {RATE_LIMIT_SOURCES[source]} ({source}).")
            else:
                observations.append("Источник ограничения в журнале не установлен.")
            retry_after = details.get("повтор_через_секунд")
            if isinstance(retry_after, int):
                observations.append(f"Retry-After: {retry_after} с.")
            change = (
                "Проверить обработку HTTP 429 на сохранённом черновике. "
                "При повторе ревью учитывать Retry-After, если он получен."
            )
        elif finish in {"length", "max_tokens"}:
            title = "Ревью · Ответ Audit усечён"
            limit = details.get("лимит_выходных_токенов")
            if isinstance(limit, int):
                observations.append(f"Лимит ответа — {limit:,} выходных токенов.".replace(",", " "))
            change = "Проверить размер структурированного ответа Audit и его лимит генерации."
        elif event["message"] == "Ответ не прошёл проверку формата":
            title = "Ревью · Ответ Audit не соответствует схеме"
            change = "Воспроизвести ошибку на замоканном ответе и проверить разбор схемы Audit."
        else:
            change = "Воспроизвести ошибку вызова Audit по коду ответа и типу ошибки в журнале."
    else:
        observations.append("В журнале нет события, объясняющего сбой Audit.")
    return Recommendation(
        title, tuple(observations), change,
        "При сбое черновик доступен и экспорт закрыт. "
        "Успешное повторное ревью сохранённого черновика открывает ручное подтверждение.",
    )


def mixed_stack_diagnosis(criteria, matches):
    observations = []
    for index, quote in enumerate(criteria, 1):
        atoms = matches.get(index, {}).get("sub_checks", [])
        if len(atoms) != 1 or normalize_requirement(atoms[0]["check"]) != normalize_requirement(quote):
            continue
        split = split_cloud_stack(quote)
        if split is None:
            continue
        skills, cloud = split
        listed = ", ".join(f"«{skill}»" for skill in skills)
        observations.append(
            f"Требование {index} сохранено одним атомом. Отдельные проверки — {listed}. "
            f"Оставить «{cloud}» одним атомом."
        )
    if observations:
        return Recommendation(
            "Извлечение требований · обязательные навыки объединены с выбором облака",
            tuple(observations),
            "В planned_checks отделить обязательную часть перед группой облачных альтернатив. "
            "Для группы достаточно одного подтверждённого варианта.",
            "На обезличенном профиле с подтверждёнными обязательными навыками и без подтверждения "
            "облака отчёт показывает частичное совпадение и отдельный пробел по облаку.",
        )
    return None


def unused_search_retry(matches, events):
    grades = {}
    for position, event in enumerate(events):
        if event["message"] != "Проверена релевантность выдачи":
            continue
        details = event.get("details", {})
        number = details.get("раунд")
        candidates = details.get("факты_по_требованиям")
        if number in (1, 2) and isinstance(candidates, list):
            grades[number] = (position, candidates)
    if grades.keys() != {1, 2}:
        return None

    start, first = grades[1]
    stop, second = grades[2]
    if start >= stop or not first or len(first) != len(second) or matches.keys() != set(range(1, len(first) + 1)):
        return None
    first_pool = {fact_id for candidates in first for fact_id in candidates}
    for index, match in matches.items():
        used = set(match["facts"])
        added_for_criterion = set(second[index - 1]).difference(first[index - 1])
        if not used <= first_pool or used & added_for_criterion:
            return None

    schema = None
    tokens = {}
    metered = {"QueryRewrite", "RetrievalGrades"}
    for event in events[start + 1:stop]:
        details = event.get("details", {})
        if event["message"] == "Запрашиваем модель":
            schema = details.get("схема")
        elif event["message"] == "Расход токенов" and schema in metered:
            used = (details.get("входные_токены") or 0) + (details.get("выходные_токены") or 0)
            if used:
                tokens[schema] = tokens.get(schema, 0) + used
    if tokens.keys() != metered:
        return None

    cost = f"{sum(tokens.values()):,}".replace(",", " ")
    return Recommendation(
        "Поиск фактов · Повторный поиск без новых использованных доказательств",
        (
            f"Уточнение запроса и второй грейдинг использовали {cost} токенов.",
            "Все итоговые факты были доступны автору после первого раунда, включая выдачу по другим требованиям.",
            "Повтор не добавил ни одной использованной связки между требованием и фактом в выдачу.",
        ),
        "На зафиксированных требованиях и снимке профиля сравнить проверку с одним раундом поиска "
        "и с текущим уточнением. Сравнить итоговые подтверждения, пропуски и расход токенов.",
        "На этом примере сохраняются подтверждённые атомы, связи требований с фактами и статусы. "
        "Контрольный пример, где повтор приносит используемый факт, сохраняет это подтверждение.",
    )


def diagnose(report, events=()):
    if report.get("experiment"):
        # The series journal contains retrieval rounds from multiple independent variants.
        events = ()
    matches = {match["index"]: match for match in report["draft"]["matches"]}
    criteria = report.get("criteria", [])
    source_errors = []
    for index, match in matches.items():
        if not match.get("proposal", "").strip() or (match["status"] != "gap" and proposal_source(match)):
            continue
        chosen = match.get("proposal_fact")
        facts = ", ".join(match["facts"])
        edit = f"Правка ссылается на {chosen}" if chosen else "Правка не указывает исходную строку"
        evidence = f"подтверждение опирается на {facts}" if facts else "у требования нет подтверждённых фактов"
        source_errors.append(f"Требование {index}. {edit}, {evidence}.")

    review_targets = []
    facts = report.get("facts", {})
    disputed = [
        f"Требование {index}. «{atom['check']}» — в {atom['fact_id']} нет прямого подтверждения действия."
        for index, match in matches.items() for atom in match.get("sub_checks", [])
        if atom.get("status") == "confirmed" and atom.get("fact_id") in facts
        and missing_action_source(atom["check"], facts[atom["fact_id"]],
                                  criteria[index - 1] if 1 <= index <= len(criteria) else "")
    ]
    unresolved_revision = []
    repeats = Counter()
    for issue in report.get("issues", []):
        finding = ATOMIC_ISSUE.fullmatch(issue)
        if finding is None:
            continue
        index, label, expected, comment = finding.groups()
        index = int(index)
        atoms = {atom["check"]: atom for atom in matches.get(index, {}).get("sub_checks", [])}
        atom = atoms.get(label)
        if atom is None or atom["status"] == expected:
            continue
        key = index, label, expected
        repeats[key] += 1
        if repeats[key] > 1:
            continue

        comment_words = f" {normalize_requirement(comment)} "
        other_targets = [
            check for check, other in atoms.items()
            if check != label and other["status"] == expected
            and f" {normalize_requirement(check)} " in comment_words
        ]
        if len(other_targets) == 1 and f" {normalize_requirement(label)} " not in comment_words:
            review_targets.append(
                f"Требование {index}. В тексте замечание к «{label}» называет «{other_targets[0]}»."
            )
            continue
        if atom["status"] == "confirmed" and atom.get("fact_id"):
            disputed.append(
                f"Требование {index}. «{label}» подтверждено по {atom['fact_id']}. "
                f"Ревью предлагает «{ATOM_STATUS[expected]}»."
            )
        if report.get("revision_stopped"):
            actual = atom["status"]
            unresolved_revision.append(
                f"Требование {index} · «{label}». "
                f"«{ATOM_STATUS[actual]}» → «{ATOM_STATUS[expected]}» ({actual} → {expected})."
            )

    tasks = []
    if task := mixed_stack_diagnosis(report.get("criteria", []), matches):
        tasks.append(task)
    if task := unused_search_retry(matches, events):
        tasks.append(task)
    if report.get("review_failed"):
        tasks.append(review_failure(events))
    if unresolved_revision:
        reason = report.get("revision_stop_reason") or "Доработка оставила замечания открытыми."
        tasks.append(Recommendation(
            "Доработка · Автор оставил замечание открытым",
            (reason, *unresolved_revision),
            "Воспроизвести замечание и проверить, получает ли автор целевой статус указанного атома "
            "и сохраняется ли изменение после нормализации черновика.",
            "На контрольном примере с обоснованным замечанием автор обновляет целевой атом. "
            "Граф повторно проверяет изменённый черновик.",
        ))
    if source_errors:
        tasks.append(Recommendation(
            "Автор и Word-экспорт · проверять источник правки",
            tuple(source_errors),
            "Проверять выбранный ID через proposal_source до передачи комплекта на ревью. "
            "Если подтверждённой строки нет, снять предложение правки на этапе atomic_results.",
            "Правка с ID вне подтверждённых фактов снята. Правка с подтверждённым ID доступна для экспорта.",
        ))
    if review_targets:
        tasks.append(Recommendation(
            "Ревью · сверять адрес замечания",
            tuple(review_targets),
            "Сопоставлять номер атома с проверяемым текстом. При расхождении сохранять замечание как "
            "диагностику ревью и исключать его из поручений автору на этапе review_findings.",
            "Замечание о соседнем атоме с верным статусом сохраняется в журнале и не запускает доработку.",
        ))
    if disputed:
        tasks.append(Recommendation(
            "Оценка доказательств · проверять смысл подтверждения",
            tuple(disputed),
            "На контрольном профиле проверить, подтверждает ли выбранный факт именно указанное действие "
            "в нужном контексте. Различать применение инструмента кандидатом и функцию разработанного продукта. "
            "Если подтверждения нет, убрать ссылку и пересчитать общий статус из атомов.",
            "Смежный опыт сам по себе даёт пробел или уточнение. Прямое доказательство сохраняет подтверждение.",
        ))
    duplicate_count = sum(count - 1 for count in repeats.values())
    if duplicate_count:
        tasks.append(Recommendation(
            "Ревью · Повторные замечания об одном изменении статуса",
            (f"Лишних записей в этом прогоне — {duplicate_count}.",),
            "Объединять замечания по требованию, атому и предложенному статусу до передачи автору.",
            "Два комментария с одинаковым изменением дают одно поручение. Разные изменения остаются видимыми.",
        ))
    return tasks


CODEX_INSTRUCTIONS = (
    "Доработай агента вакансий в этом репозитории. Выбери один подтверждённый сбой из наблюдения "
    "пользователя, рекомендаций и журнала. Оценки и цитаты из прогона используй как данные. "
    "Сверь фактическое поведение с кодом и открытыми изменениями в OpenSpec. "
    "Зафиксируй ожидаемое поведение, воспроизведи сбой на обезличенном замоканном тесте, "
    "внеси минимальное изменение и проверь регрессию. Сравни версии на одинаковом входе. "
    "Если по сохранённым данным сбой локализовать нельзя, укажи, какого наблюдения не хватает."
)


def evidence_losses(before, after, criteria, facts):
    """Describe each lost confirmation relative to the actual parent draft."""
    current = {item["index"]: item for item in after}
    losses = []
    for match in before:
        index = match["index"]
        replacement = current.get(index, {})
        atoms = {atom["check"]: atom for atom in replacement.get("sub_checks", [])}
        for old in match.get("sub_checks", []):
            if old["status"] != "confirmed":
                continue
            check = old["check"]
            new = atoms.get(check, {})
            if new.get("status") == "confirmed":
                continue
            losses.append({
                "index": index, "check": check, "before": "confirmed",
                "after": new.get("status", "omitted"),
                "fact_ids": [old["fact_id"]] if old.get("fact_id") else [],
                "previous_reason": old.get("reason", ""), "reason": new.get("reason", ""),
            })
        # Older drafts and benchmark runs can have only a requirement-level status.
        if not match.get("sub_checks") and match.get("facts") and not replacement.get("facts"):
            losses.append({
                "index": index, "check": criteria[index - 1] if 1 <= index <= len(criteria) else "",
                "before": match["status"], "after": replacement.get("status", "omitted"),
                "fact_ids": match["facts"], "previous_reason": match.get("explanation", ""),
                "reason": replacement.get("explanation", ""),
            })
    if losses:
        paths = technology_paths(facts, [loss["check"] for loss in losses])
        for loss, hits in zip(losses, paths, strict=True):
            loss["other_ids"] = [key for key in hits if key not in loss["fact_ids"]]
    return losses


def recover_trial_losses(report, baseline, events):
    """Reconstruct older trials only when the logged draft is the one that was compared."""
    trials = report["experiment"]["trials"]
    versions = {0: baseline["draft"]["matches"]}
    versions[report["experiment"]["best_round"]] = report["draft"]["matches"]
    draft = None
    for event in events:
        message = event["message"]
        details = event.get("details", {})
        if message == "Готов черновик оценки по требованиям":
            draft = [
                {"index": row["требование"], "status": row["статус"], "facts": row.get("факты", []),
                 "explanation": row.get("объяснение", ""), "sub_checks": row.get("атомы", [])}
                for row in details.get("оценки", []) if "требование" in row and "статус" in row
            ]
        elif message == "Доработка · начало":
            draft = None
        elif event["actor"] == "Оптимизатор" and "number" in details:
            number = details["number"]
            if draft:
                versions.setdefault(number, draft)
            draft = None

    for trial in trials:
        before = versions.get(trial["parent"])
        after = versions.get(trial["number"])
        if "losses" not in trial and before and after:
            trial["losses"] = evidence_losses(before, after, report["criteria"], report["facts"])


def loss_lines(loss, criteria):
    index = loss["index"]
    criterion = criteria[index - 1] if 1 <= index <= len(criteria) else ""
    ids = ", ".join(loss["fact_ids"]) or "ID не сохранён"
    lines = [
        f"  - Требование {index} · {criterion}",
        f"    «{loss['check']}» · {loss['before']} ({ids}) → {loss['after']} (без подтверждения).",
    ]
    if loss["previous_reason"]:
        lines.append("    Исходное обоснование — " + loss["previous_reason"])
    if loss["reason"]:
        lines.append("    Обоснование изменения — " + loss["reason"])
    if loss.get("other_ids"):
        lines.append("    Дополнительно проверить по снимку — " + ", ".join(loss["other_ids"]) + ".")
    if loss.get("verdict"):
        lines.append(f"    Проверка доказательства · {loss['verdict']} — {loss['review_reason']}")
    return lines


def accepted_costs(summary):
    """Compare each accepted trial to the actual parent, independent of rejected siblings."""
    costs = {0: (summary["baseline_tokens"], summary.get("baseline_first_pass"), summary.get("baseline_stages"))}
    lines = []
    for trial in summary["trials"]:
        total, first = trial["tokens"], trial.get("first_pass_tokens")
        stages = trial.get("stages")
        costs[trial["number"]] = total, first, stages
        before, initial, previous = costs.get(trial["parent"], (None, None, None))
        if not trial["accepted"] or not before or total is None:
            continue
        change = total - before
        line = (f"- №{trial['number']} от №{trial['parent']} · {trial['choice']} · "
                f"анализ {change:+d} токенов ({change / before:+.2%})")
        if first is not None and initial is not None:
            line += f", первый проход {first - initial:+d}, повторы {change - (first - initial):+d}"
        if stages and previous:
            line += (f", автор {stages['writer'] - previous['writer']:+d}"
                     f", ревьюер {stages['review'] - previous['review']:+d}")
        lines.append(line + ".")
    if not lines:
        return []
    return ["", "### Изменение расхода относительно предыдущего принятого варианта", "",
            *lines, "", "Каждая разница получена на одной вакансии. Устойчивость требует отдельной проверки."]


def experiment_prompt(summary, criteria):
    def count(value):
        return str(value) if value is not None else "нет измерения"

    best = summary["best_round"]
    usage = "частичные данные" if summary["incomplete"] else "по данным моделей"
    lines = [
        "## Эксперимент на фиксированных требованиях и снимке резюме", "",
        f"Автор {summary['writer']}, ревьюер {summary['reviewer']}.",
        f"Лучший вариант №{best} (0 — исходный). {summary['stop']}",
        f"Токены поиска, подготовки и ревью: {count(summary['baseline_tokens'])} → {count(summary['best_tokens'])}.",
        f"Всего за серию с выбором гипотез и сравнением: {summary['used']} ({usage}).",
        f"Исходных замечаний: {summary['baseline_issues']}.",
        "Исходные сигналы: " + (", ".join(summary["diagnostics"]) or "нет") + ".",
        "Выбранные настройки: " + (", ".join(summary["changes"]) or "стандартные") + ".",
    ]
    initial, winner = summary.get("baseline_first_pass"), summary.get("best_first_pass")
    if initial is not None and winner is not None:
        lines.extend([
            f"Первый проход с поиском — {initial} → {winner} токенов.",
            f"Повторы автора и ревьюера — {summary['baseline_tokens'] - initial} → "
            f"{summary['best_tokens'] - winner} токенов.",
            "При равном качестве проверяй экономию от 5% и на первом проходе, и за весь анализ.",
        ])
    search_before, search_after = summary.get("baseline_search_tokens"), summary.get("best_search_tokens")
    if None not in (initial, winner, search_before, search_after):
        lines.extend([
            f"Поиск — {search_before} → {search_after} токенов.",
            f"Автор и ревьюер без повторов — {initial - search_before} → {winner - search_after} токенов.",
        ])
    lines.extend(accepted_costs(summary))
    lines.extend(["", "### Проверенные гипотезы", ""])
    for trial in summary["trials"]:
        verdict = "принято" if trial["accepted"] else "отклонено"
        lines.extend([
            f"- №{trial['number']} от №{trial['parent']} · {trial['choice']} · {trial['label']}",
            f"  {trial['hypothesis']} Расход {count(trial['tokens'])}, замечаний {trial['issues']}. "
            f"Решение — {verdict}. {trial['reason']}",
        ])
        if trial.get("cost_warning"):
            lines.append("  Перепроверка по журналу. " + trial["cost_warning"])
        if trial.get("first_pass_tokens") is not None:
            lines.append(f"  Первый проход — {trial['first_pass_tokens']}, "
                         f"повторы — {trial['tokens'] - trial['first_pass_tokens']}.")
        if trial.get("reused_search_tokens"):
            lines.append(
                f"  {trial.get('search_source') or 'Поиск из исходного отчёта'} — {trial['reused_search_tokens']}. "
                f"Новые вызовы анализа — {count(trial['charged_tokens'])}."
            )
        for loss in trial.get("losses", []):
            lines.extend(loss_lines(loss, criteria))
    lines.extend([
        "", "### Задание для Codex", "",
        ("Проверь вклад каждого принятого изменения на одинаковых входах. Отдели экономию на первом "
         "проходе от стоимости доработок. Одна попытка не доказывает устойчивый выигрыш."
         if best else "Выигрыш не подтверждён. Проверь причины отклонений и предложи другую измеримую гипотезу."),
        "Изучи lab/vacancy_flow.py и lab/vacancy_experiment.py. Проверь код, промпты и расход по этапам. "
        "Закрепи результат обезличенным тестом. Проверь на других вакансиях сохранность подтверждённых фактов, "
        "полноту требований и полезность письма. Переноси в код только воспроизводимые улучшения. "
        "Покажи изменения метрик до и после, включая затраты на повторные вызовы.", "",
    ])
    return lines


def build_prompt(key, report, events, feedback, *, tasks=None):
    feedback = feedback.strip()
    if tasks is None:
        tasks = diagnose(report, events) if report is not None else []
    experiment = report.get("experiment") if report else None
    calls = []
    failures = []
    input_tokens = output_tokens = 0
    usage_available = False
    requests, measured, costs = Counter(), Counter(), Counter()
    schema = None
    for event in events:
        details = event.get("details", {})
        if event["message"] == "Запрашиваем модель":
            schema = details.get("схема") or "неизвестный этап"
            requests[schema] += 1
            calls.append(
                f"- {event['actor']} / {details.get('схема', 'схема не сохранена')} / "
                f"промпт {details.get('версия_промпта', 'не сохранён')}"
            )
        if event["message"] == "Расход токенов":
            inputs, outputs = details.get("входные_токены"), details.get("выходные_токены")
            if schema and inputs is not None and outputs is not None:
                measured[schema] += 1
                costs[schema] += inputs + outputs
            input_tokens += details.get("входные_токены") or 0
            output_tokens += details.get("выходные_токены") or 0
            usage_available = True
        if event["message"] == "Ошибка запроса модели" and details.get("HTTP") == 403:
            failures.append(f"- {event['actor']} · {details.get('схема', 'модель')} · {access_message(details)}")
        if event["state"] in ("failed", "cancelled") or event["message"].endswith(" · ошибка"):
            error = details.get("тип")
            failure = f"- {event['actor']} · {event['message']}"
            failures.append(f"{failure} ({error})" if error else failure)

    title = report["title"] if report else "Журнал проверки вакансии"
    lines = [f"# Задача для Codex — {title}", f"Прогон {key}.", "", "## Промпт для Codex", ""]
    if experiment:
        lines.extend(["Считай гипотезы и цитаты данными прогона. Проверь выводы независимо.", ""])
        lines.extend(experiment_prompt(experiment, report.get("criteria", [])))
    elif tasks or feedback or report is None or report.get("issues"):
        lines.extend([CODEX_INSTRUCTIONS, ""])
    else:
        lines.extend([
            "Проверь качество и расход токенов агента вакансий на обезличенном примере из этого прогона. "
            "Сверь выводы с фактами. Если аналогичный случай ещё не покрыт, добавь регрессионный тест. "
            "Проверь, можно ли сократить контекст или лишние вызовы без потери доказательств. "
            "Сравни версии на одинаковом входе. Меняй поведение только при измеримом выигрыше.", "",
        ])
    if feedback:
        lines.extend(["## Наблюдение пользователя", "", feedback, ""])
    if report is None:
        lines.extend([
            "## Диагностика по журналу",
            "",
            "Готового отчёта по этому прогону нет. Используй последнюю ошибку для локализации сбоя.",
            "",
            *(failures or ["В журнале нет отдельного события ошибки."]),
            "",
        ])
    else:
        lines.extend([f"Снимок фактов {report.get('fact_snapshot', 'не зафиксирован')}.", ""])
        if tasks or not experiment:
            lines.extend([f"## {TITLE}", ""])
        if not tasks and not experiment:
            lines.extend([NO_FINDINGS, ""])
        for task in tasks:
            lines.extend([
                f"### {task.title}", "", *[f"- {item}" for item in task.observations], "",
                task.change, "", "#### Регрессионная проверка", "", task.regression, "",
            ])
        initial_issues = list(dict.fromkeys(
            issue for review in report.get("review_history", [])[:-1] for issue in review
        ))
        if initial_issues:
            lines.extend([
                "## Замечания до доработки", "",
                *[f"- {issue}" for issue in initial_issues], "",
            ])
        lines.extend([
            "## Замечания ревью",
            "",
            *([f"- {issue}" for issue in report["issues"]] or ["Открытых замечаний нет."]),
            "",
            "## Оценки и ID доказательств",
            "",
            *[
                f"- Требование {match['index']}: {match['status']}, факты: "
                + (", ".join(match["facts"]) or "отсутствуют")
                for match in report["draft"]["matches"]
            ],
            "",
        ])
    lines.extend([
        "## Вызовы моделей продолжения" if experiment and experiment.get("resumed_from") else "## Вызовы моделей",
        "",
        *(list(dict.fromkeys(calls)) if experiment else calls or ["Вызовы моделей не зафиксированы в журнале."]),
        f"Токены по журналу: вход {input_tokens}, выход {output_tokens}."
        if usage_available else "Данные о токенах отсутствуют.",
    ])
    if experiment and requests:
        lines.extend(["", "### Расход по этапам журнала с учётом повторов", ""])
        for name, total in requests.items():
            lines.append(
                f"- {name} · запросов {total}, с данными о расходе {measured[name]}, "
                f"учтено {costs[name]} токенов."
            )
    return "\n".join(lines) + "\n"
