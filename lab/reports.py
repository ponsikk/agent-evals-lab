import json

from .finding_eval import LABELS, final_review_eval


def markdown(s, kind):
    lines = [
        f"# {s['spec']['title']}",
        "",
        f"Запуск {s['run_id']} · {s['mode']} / {s['policy']}",
        "",
    ]
    if s.get("estimate_status") == "rejected":
        lines += ["**Смета отклонена после проверки. Суммы приведены для разбора.**", ""]
    if kind == "spec":
        lines += ["## Бриф", s["brief"], "", "## Требования"]
        for r in s["spec"]["requirements"]:
            lines += [f"- **{r['key']}** {r['title']}. Приёмка: {r['acceptance']}"]
        lines += [
            "",
            "## Открытые вопросы",
            *["- " + q for q in s["spec"]["questions"]],
            "",
            "## Учебная смета · 1 500 ₽/ч",
        ]
        for r in s["estimate"]["rows"]:
            lines += [
                f"- {r['title']} — вручную {r['manual']} ч, с AI {r['assisted']} ч ({r['assisted_rub']} ₽). {r['basis']}"
            ]
        lines += [
            f"Итого вручную: {s['estimate']['manual_rub']} ₽. С AI: {s['estimate']['assisted_rub']} ₽."
        ]
        if diff := s.get("comparison"):
            lines += [
                "",
                f"## Изменение сметы: {diff['delta']:+d} ₽",
                f"Предыдущая версия: {diff['previous']}",
            ]
            lines += [
                f"- {r['change']} · {r['title']} · {r['delta']:+d} ₽"
                for r in diff["rows"]
            ]
    else:
        lines += ["## Независимые проверки"]
        for c in s["checks"]:
            lines += [
                f"- {'PASS' if c['ok'] else 'FAIL'} · {c['name']} "
                + ", ".join(c.get("missing", []))
            ]
        review = final_review_eval(s)
        if review is not None:
            lines += ["", "## Замечания финального ревью"]
            for group, label in LABELS.items():
                lines.append(f"- {label} · {review['counts'][group]}")
            for item in review["items"]:
                lines.append(f"- {LABELS[item['group']]} · {item['headline']}")
                if item["source"]:
                    lines.append(f"  {item['source']} · «{item['quote']}»")
        lines += [
            "",
            "## Ход выполнения",
            json.dumps(s["history"], ensure_ascii=False, indent=2),
            "",
            "## Вызовы MCP",
            json.dumps(s["estimate"]["tools"], ensure_ascii=False, indent=2),
            "",
            f"Время: {s['seconds']} с. Автор: {s['writer']}. Ревьюер: {s['reviewer']}.",
        ]
    return "\n".join(lines) + "\n"
