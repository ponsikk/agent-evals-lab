from collections import Counter

from .domain import BASE, CHANGE, RECOVERY

# Held-out teaching keys, never included in model prompts.
REFERENCE = {
    BASE: {"contract", "booking", "conflict", "retry", "qa"},
    RECOVERY: {"contract", "booking", "conflict", "retry", "qa"},
    CHANGE: {"contract", "booking", "conflict", "retry", "qa", "series", "series_qa"},
}


def estimate_checks(spec, bill):
    rows = bill["rows"]
    keys = [r["key"] for r in spec["requirements"]]
    row_keys = [r["key"] for r in rows]
    arithmetic = bill["rate"] == 1500
    for column in ("manual", "assisted"):
        total = sum(r[column] * 1500 for r in rows)
        arithmetic &= total == bill[column + "_rub"] and all(
            r[column + "_rub"] == r[column] * 1500 for r in rows
        )
    counts = Counter(row_keys)
    return [
        {
            "scope": "estimate",
            "name": "Строки и итоги по ставке 1 500 ₽/ч",
            "ok": arithmetic,
        },
        {
            "scope": "estimate",
            "name": "Одна строка на каждое требование",
            "ok": sorted(keys) == sorted(row_keys) and len(keys) == len(set(keys)),
            "missing": sorted(set(keys) - set(row_keys)),
            "extra": sorted(set(row_keys) - set(keys)),
            "duplicate": sorted(key for key, n in counts.items() if n > 1),
        },
    ]


def coverage_check(brief, keys):
    missing = sorted(REFERENCE[brief] - set(keys))
    return {
        "scope": "spec",
        "name": "Покрытие учебного брифа",
        "ok": not missing,
        "missing": missing,
    }


def evaluate(state):
    checks = estimate_checks(state["spec"], state["estimate"])
    if state["mode"] == "demo":
        checks.append(
            coverage_check(
                state["brief"], [r["key"] for r in state["spec"]["requirements"]]
            )
        )
    return checks
