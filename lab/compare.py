def compare(previous, current):
    """Compare estimates at the same synthetic rate by stable requirement key."""
    old = {r["key"]: r for r in previous["estimate"]["rows"]}
    new = {r["key"]: r for r in current["estimate"]["rows"]}
    changes = []
    for key in dict.fromkeys([*old, *new]):
        before, after = old.get(key), new.get(key)
        if before == after:
            continue
        delta = (after["assisted_rub"] if after else 0) - (
            before["assisted_rub"] if before else 0
        )
        changes.append(
            {
                "key": key,
                "title": (after or before)["title"],
                "delta": delta,
                "change": "Добавлена"
                if before is None
                else "Удалена"
                if after is None
                else "Изменена",
            }
        )
    return {
        "previous": previous["run_id"],
        "rows": changes,
        "delta": current["estimate"]["assisted_rub"]
        - previous["estimate"]["assisted_rub"],
    }
