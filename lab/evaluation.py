from .domain import BASE, CHANGE

# Acceptance fixtures are consumed only after the graph finishes.
REFERENCE = {
    BASE: {"contract", "booking", "conflict", "retry", "qa"},
    CHANGE: {"contract", "booking", "conflict", "retry", "qa", "series", "series_qa"},
}


def evaluate(state):
    bill = state["estimate"]
    rows = bill["rows"]
    keys = [r["key"] for r in state["spec"]["requirements"]]
    row_keys = [r["key"] for r in rows]
    arithmetic = bill["rate"] == 1500
    for column in ("manual", "assisted"):
        total = sum(r[column] * 1500 for r in rows)
        arithmetic &= total == bill[column + "_rub"] and all(
            r[column + "_rub"] == r[column] * 1500 for r in rows
        )
    checks = [
        {"name": "Строки и итоги по ставке 1 500 ₽/ч", "ok": arithmetic},
        {
            "name": "Одна строка на каждое требование",
            "ok": sorted(keys) == sorted(row_keys) and len(keys) == len(set(keys)),
        },
    ]
    if state["mode"] == "demo":
        missing = sorted(REFERENCE[state["brief"]] - set(keys))
        checks.append(
            {"name": "Покрытие учебного брифа", "ok": not missing, "missing": missing}
        )
    return checks
