"""Gold labels stay outside of the agent state. This suite evaluates matching only."""

from .vacancy_flow import DEMO_FACTS, DEMO_JOB

CASES = (
    ("Нужен FastAPI.", "matched", ["F1"]),
    ("Обязателен коммерческий опыт с Kubernetes.", "gap", []),
    ("Нужен производственный опыт интеграции агентов по A2A.", "partial", ["F2"]),
    ("Нужен PostgreSQL.", "matched", ["F3"]),
    ("Нужен GraphRAG.", "gap", []),
)


def benchmark_input(mode):
    return {
        "benchmark": True,
        "text": DEMO_JOB,
        "mode": mode,
        "language": "ru",
        "criteria": [quote for quote, _, _ in CASES],
        "facts": {f"F{i}": f for i, f in enumerate(DEMO_FACTS.splitlines(), 1)},
    }


def grade(matches):
    rows = []
    for i, (quote, status, ids) in enumerate(CASES, 1):
        found = [m for m in matches if m["index"] == i]
        match = found[0] if len(found) == 1 else {}
        rows.append(
            {
                "criterion": quote,
                "expected": status,
                "actual": match.get("status"),
                "passed": match.get("status") == status
                and set(match.get("facts", [])) == set(ids),
                "expected_ids": ids,
                "actual_ids": match.get("facts", []),
            }
        )
    return {
        "rows": rows,
        "passed": sum(row["passed"] for row in rows),
        "total": len(rows),
    }
