"""Independent labels, deterministic metrics and paired comparisons by vacancy."""

from collections import Counter, defaultdict
from random import Random
from statistics import mean, pstdev

from .vacancy_word import proposal_source
from .vacancy_versions import digest

SPLITS = ("train", "dev", "test")
MIN_CASES = 3
RANK = {"matched": 2, "partial": 1, "gap": 0}
PROBLEMS = {
    "coverage": ("Пропущенные или повторяющиеся требования", "lab/vacancy_flow.py"),
    "status": ("Расхождение статуса с эталоном", "lab/vacancy_atoms.py"),
    "proof": ("Неверные или пропущенные ссылки на опыт", "lab/vacancy_flow.py"),
    "unsupported": ("Лишнее подтверждение", "lab/vacancy_atoms.py"),
    "retrieval": ("Поиск не вернул эталонный факт", "lab/vacancy_retrieval.py"),
    "review": ("Ревью не пройдено", "lab/vacancy_review.py"),
    "letter": ("Отсутствует письмо или резюме", "lab/vacancy_flow.py"),
    "edits": ("Нарушены правила правок резюме", "lab/vacancy_flow.py"),
    "unstable": ("Разные оценки на повторных прогонах", "lab/vacancy_flow.py"),
    "cost": ("Расход токенов вырос", "lab/vacancy_experiment.py"),
}


def validate_gold(report, rows):
    if len(rows) != len(report["criteria"]):
        raise ValueError("Проверьте каждое требование.")
    result = []
    for i, (status, ids) in enumerate(rows, 1):
        if status not in RANK or (status == "gap") != (not ids) or set(ids) - report["facts"].keys():
            raise ValueError(f"№{i}. Для подтверждения укажите факты из снимка, для пробела снимите все отметки.")
        result.append({"status": status, "facts": sorted(set(ids))})
    return result


def score(report, gold):
    draft = report["draft"]
    matches = draft["matches"]
    index = {m["index"]: m for m in matches}
    errors = defaultdict(list)
    seen = Counter(m["index"] for m in matches)
    if set(seen) - set(range(1, len(gold) + 1)):
        errors["coverage"].append(0)
    available = {key for group in report.get("ranked", []) for key in group}
    correct, statuses, proofs, edits = [], [], [], []
    signature = []
    for i, label in enumerate(gold, 1):
        m = index.get(i, {})
        ids, expected = set(m.get("facts", [])), set(label["facts"])
        status = m.get("status")
        checks = m.get("sub_checks", [])
        planned = report.get("criterion_sub_checks") or []
        coverage = seen[i] == 1 and (not planned or (
            i <= len(planned) and Counter(a["check"] for a in checks) == Counter(planned[i-1])
        ))
        if not coverage:
            errors["coverage"].append(i)
        if status == label["status"]:
            statuses.append(i)
        else:
            errors["status"].append(i)
        if ids == expected:
            proofs.append(i)
        else:
            errors["proof"].append(i)
        if expected - available:
            errors["retrieval"].append(i)
        atoms = {a.get("fact_id") for a in checks if a["status"] == "confirmed"}
        if (ids - expected or ids - available or ids - report["facts"].keys()
                or RANK.get(status, -1) > RANK[label["status"]] or (checks and atoms != ids)
                or bool(ids) != (status in ("partial", "matched"))):
            errors["unsupported"].append(i)
        elif coverage and i in statuses and i in proofs:
            correct.append(i)
        if m.get("proposal", "").strip():
            source = proposal_source(m)
            if not source or source not in expected or source in edits or len(edits) >= 3:
                errors["edits"].append(i)
            edits.append(source)
        signature.append((i, status, sorted(ids), [(a["status"], a.get("fact_id")) for a in checks]))
    if not draft["letter"].strip() or not draft["resume"].strip():
        errors["letter"].append(0)
    if report.get("review_failed") or report.get("issues"):
        errors["review"].append(0)
    return dict(total=len(gold), correct=correct, statuses=statuses, proofs=proofs,
                errors=dict(errors), signature=digest(signature))


def sample_counts(cases):
    return {split: len({c["vacancy"] for c in cases if c["split"] == split and c["gold"]}) for split in SPLITS}


def interval(values):
    rng = Random(2026)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(2000))
    return [round(samples[49], 8), round(samples[1949], 8)]


def compare(pairs):
    """Resample vacancies, never individual atoms, repeats or resumes."""
    grouped = defaultdict(list)
    failures = set()
    for pair in pairs:
        a, b = pair["base"], pair["candidate"]
        grouped[pair["vacancy"]].append(pair)
        if any(b["errors"].get(k) for k in ("unsupported", "coverage", "review", "edits", "letter")):
            failures.add("Неподтверждённые выводы, неполный результат или ошибка ревью")
        if any(set(a[k]) - set(b[k]) for k in ("correct", "statuses", "proofs")):
            failures.add("Утеряно верное совпадение с эталоном")
        if set(b["errors"].get("retrieval", [])) - set(a["errors"].get("retrieval", [])):
            failures.add("Потеря эталонного факта при поиске")

    def per_case(fn):
        return [mean(fn(p) for p in group) for group in grouped.values()]

    result = {"cases": len(grouped), "pairs": len(pairs)}
    for arm in ("base", "candidate"):
        counts = defaultdict(list)
        for pair in pairs:
            counts[pair["case"]].append(pair[arm])
        result[arm] = {
            "quality": round(100 * mean(per_case(lambda p: len(p[arm]["correct"]) / p[arm]["total"])), 2),
            "tokens": sum(p[arm]["tokens"] for p in pairs),
            "first": sum(p[arm]["first"] for p in pairs),
            "unstable": sum(len({r["signature"] for r in rows}) > 1 for rows in counts.values()),
            "variation": round(mean(pstdev(r["tokens"] for r in rows) for rows in counts.values()), 1),
            "unsupported": sum(len(p[arm]["errors"].get("unsupported", [])) for p in pairs),
        }
    if result["candidate"]["unstable"] > result["base"]["unstable"]:
        failures.add("Больше нестабильных оценок")
    if len(grouped) < MIN_CASES:
        failures.add("Мало разных вакансий")
    quality = interval(per_case(lambda p: (len(p["candidate"]["correct"]) - len(p["base"]["correct"]))
                                 / p["base"]["total"]))
    savings = interval(per_case(lambda p: 1 - p["candidate"]["tokens"] / p["base"]["tokens"]))
    first = interval(per_case(lambda p: 1 - p["candidate"]["first"] / p["base"]["first"]))
    cheaper = (savings[0] >= .05 and first[0] >= .05 and
               all(result["candidate"][k] <= .95 * result["base"][k] for k in ("first", "tokens")))
    better = quality[0] > 0 and result["candidate"]["tokens"] <= result["base"]["tokens"]
    if not (cheaper or better):
        failures.add("Нет устойчивого роста качества или экономии от 5%")
    result.update(quality_ci=quality, saving_ci=savings, first_ci=first, failures=sorted(failures))
    return result


def codex_task(run):
    clusters = defaultdict(dict)
    signatures = defaultdict(set)
    data = run["result"]
    lines = ["# Задача для Codex · агент вакансий", "",
             f"Серия {run['id']}. Изменение {run['choice']}.",
             f"Базовая конфигурация {run['base']}, кандидат {run['candidate']}.",
             f"Фактически учтено токенов за серию {data['used']}.", ""]
    for split, summary in data["scores"].items():
        if split == "test":
            continue
        a, b = summary["base"], summary["candidate"]
        lines.append(f"{split} · {summary['cases']} вакансий. Точность {a['quality']}% → {b['quality']}%. "
                     f"Токены с повторами {a['tokens']} → {b['tokens']}.")
    for pair in data["pairs"]:
        if pair["split"] == "test":
            continue
        key = pair["case"][:12]
        b = pair["candidate"]
        signatures[key].add(b["signature"])
        for kind, indices in b["errors"].items():
            clusters[kind][key] = sorted(set(indices + clusters[kind].get(key, [])))
        if b["tokens"] > pair["base"]["tokens"]:
            clusters["cost"][key] = []
        if len(signatures[key]) > 1:
            clusters["unstable"][key] = []
    for kind, cases in sorted(clusters.items(), key=lambda item: -len(item[1])):
        title, file = PROBLEMS[kind]
        lines.extend(["", f"## {title} · {len(cases)} примеров", f"Проверь {file}."])
        for key, indices in list(cases.items())[:5]:
            lines.append(f"- {key}" + (" · требования " + ", ".join(str(i) for i in indices if i) if any(indices) else ""))
    if not clusters:
        lines.append("Повторяющиеся ошибки по этим данным не установлены. Не делай выводов о качестве без замеров.")
    lines.extend(["", "Воспроизведи на train, проверь на dev. Устрани причину в агенте. Сохрани все верные "
                  "подтверждения и полноту требований. Неподтверждённых ссылок и ошибок ревью должно быть ноль. "
                  "Покажи точность и затраты до и после с повторами. Не меняй эталоны и методику ради результата. "
                  "Не используй закрытые примеры для настройки."])
    return "\n".join(lines)
