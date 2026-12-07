"""Typed reviewer output and deterministic vacancy export policy."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .vacancy_atoms import AtomicStatus
from .vacancy_requirements import normalize_requirement

Status = Literal["matched", "partial", "gap"]
IssueType = Literal[
    "unsupported_claim", "role_mismatch", "status_disagreement", "confirmed_gap", "editorial_note"
]
BLOCKING_TYPES = frozenset({"unsupported_claim", "role_mismatch", "status_disagreement"})
STATUS_LABELS = {"matched": "подтверждено", "partial": "частично", "gap": "нет данных"}
FIELD_LABELS = {"resume": "Раздел опыта", "letter": "Письмо", "proposal": "Правка резюме"}


class ReviewIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_type: IssueType
    comment: str = Field(min_length=1)
    fact_id: str | None = None
    index: int | None = None
    field: Literal["resume", "letter", "proposal", "explanation"] | None = None
    quote: str | None = Field(default=None, min_length=1, max_length=450)
    expected_status: Status | None = None
    atom_index: int | None = None
    expected_atom_status: AtomicStatus | None = None


class Audit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issues: list[ReviewIssue]
    needs_resume_update: bool = True
    resume_reason: str = ""


def review_findings(draft, review, evidence):
    matches = {match["index"]: match for match in draft["matches"]}
    texts = {
        "resume": draft["resume"],
        "letter": draft["letter"],
        "proposal": "\n".join(match.get("proposal", "") for match in draft["matches"]),
    }
    blockers = []
    reference_errors = []
    notes = []
    for issue in review.issues:
        if issue.issue_type not in BLOCKING_TYPES:
            notes.append(issue.model_dump(exclude_none=True))
            continue
        if issue.fact_id is not None and issue.fact_id not in evidence:
            reference_errors.append(f"Ревьюер сослался на недоступный факт {issue.fact_id}.")
            continue
        if issue.issue_type == "status_disagreement":
            match = matches.get(issue.index)
            if match and match.get("sub_checks"):
                if issue.expected_atom_status is None:
                    notes.append(issue.model_dump(exclude_none=True))
                    continue
                atoms = match["sub_checks"]
                if issue.atom_index is not None:
                    atom = atoms[issue.atom_index - 1] if 1 <= issue.atom_index <= len(atoms) else None
                else:
                    check = normalize_requirement(issue.quote or "")
                    atom = next((item for item in atoms if normalize_requirement(item["check"]) == check), None)
                if atom is None:
                    notes.append({**issue.model_dump(exclude_none=True), "reference": "unresolved_atom"})
                elif atom["status"] != issue.expected_atom_status:
                    blockers.append(
                        f"Требование {issue.index}, «{atom['check']}» → "
                        f"{issue.expected_atom_status}: {issue.comment}"
                    )
            elif match is None or issue.expected_status is None:
                reference_errors.append("Ревьюер не указал действительное требование и новый статус.")
            elif match["status"] != issue.expected_status:
                label = STATUS_LABELS[issue.expected_status]
                blockers.append(f"Требование {issue.index} · {label}: {issue.comment}")
            continue

        if issue.field == "explanation":
            field = f"Объяснение требования {issue.index}"
            match = matches.get(issue.index, {})
            text = "\n".join([
                match.get("explanation", ""),
                *(atom.get("reason", "") for atom in match.get("sub_checks", [])),
            ])
        elif issue.field is not None:
            field = FIELD_LABELS[issue.field]
            text = texts[issue.field]
        else:
            reference_errors.append("Ревьюер не указал поле черновика для замечания.")
            continue
        quote = " ".join((issue.quote or "").split())
        if quote and quote in " ".join(text.split()):
            blockers.append(f"{field}, «{quote}»: {issue.comment}")
        else:
            reference_errors.append(f"{field}: не найдена цитата, на которую сослался ревьюер.")
    return list(dict.fromkeys(blockers)), list(dict.fromkeys(reference_errors)), notes
