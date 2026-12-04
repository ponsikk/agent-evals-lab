import json


def markdown(s, kind):
    lines = [
        f"# {s['spec']['title']}",
        "",
        f"Запуск {s['run_id']} · {s['mode']} / {s['policy']}",
        "",
    ]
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
