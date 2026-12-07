"""Check review evidence against the artifact seen by that panel."""

import re
from hashlib import sha256

LABELS = {
    "grounded": "Сначала проверить по документу",
    "clarify": "Уточнить у заказчика",
    "manual": "Требует проверки человеком",
}


def finding_id(issue):
    return sha256(issue.encode("utf-8")).hexdigest()


def sources(artifact):
    yield "Бриф", artifact["brief"]
    spec = artifact["spec"]
    for req in spec["requirements"]:
        for field in ("title", "acceptance"):
            yield "ТЗ · " + req["key"], req[field]
    for i, question in enumerate(spec.get("questions", []), 1):
        yield f"Вопрос {i}", question
    for row in (artifact.get("estimate") or {}).get("rows", []):
        for field in ("title", "basis"):
            yield "Смета · " + row["key"], row[field]


def evaluate_findings(findings, artifact):
    documents = list(sources(artifact))
    items = []
    for finding in findings:
        issue = finding["issue"]
        # Older reviews supplied free text. Only a literal quotation can be recovered.
        legacy = "evidence" not in finding
        quotes = re.findall(r'«([^»]+)»|"([^"]+)"', issue) if legacy else []
        candidates = [a or b for a, b in quotes] if legacy else [finding["evidence"]]
        match = next(
            (
                (name, quote)
                for quote in candidates
                if len(quote.strip()) >= 12
                for name, body in documents
                if quote.strip() in body
            ),
            None,
        )
        kind = finding.get("kind")
        if finding["verdict"] == "confirm" and kind == "question" and match:
            group = "clarify"
        elif finding["verdict"] == "confirm" and kind in ("defect", None) and match:
            group = "grounded"
        else:
            group = "manual"
        items.append(
            {
                "issue": issue,
                "group": group,
                "source": match[0] if match else "",
                "quote": match[1] if match else "",
                "reason": finding.get("reason", ""),
                "verdict": finding["verdict"],
                "headline": finding.get("headline") or issue,
            }
        )
    return {
        "counts": {k: sum(i["group"] == k for i in items) for k in LABELS},
        "items": sorted(items, key=lambda item: list(LABELS).index(item["group"])),
    }


def final_review_eval(state):
    if state.get("estimate_status") == "rejected":
        return None
    final = next(
        (e for e in reversed(state["history"]) if e["stage"] == "Проверка сметы и ТЗ"),
        None,
    )
    if final is None:
        return None
    if "review_eval" in final:
        return final["review_eval"]
    findings = final.get("findings")
    if findings is None:
        findings = [
            {"issue": issue, "verdict": "single"} for issue in final.get("issues", [])
        ]
    return evaluate_findings(findings, state)
