"""Typed reviewer output and deterministic vacancy export policy."""

import re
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


# A reviewer sometimes labels an explicit confirmation as unsupported_claim.
# Only trust a standalone verdict after checking the quote and source references.
CONFIRMATION = re.compile(
    r"(?:^|[.!]\s+)(?:this (?:claim |statement )?is (?:fully )?supported|"
    r"(?:утверждение|формулировка|это) (?:полностью )?подтвержден[оа](?: фактами)?)\.?$", re.I,
)
QUALIFICATION = re.compile(
    r"\b(?:but|not|no|never|without|only|except|however|although|partially|partly|unsupported|"
    r"missing|unclear|unverified|overstat\w*|mismatch\w*|incorrect\w*|lack\w*|"
    r"но|однако|не|нет|лишь|только|частично|кроме|без|отсутств\w*|ошиб\w*|недостат\w*)\b|n't|\?", re.I,
)


def explicit_confirmation(issue, evidence):
    if issue.issue_type != "unsupported_claim":
        return False
    comment = issue.comment.strip()
    verdict = CONFIRMATION.search(comment)
    if not verdict or QUALIFICATION.search(comment):
        return False
    # Ignore an optional restatement of the quote. Any remaining explanation
    # must explicitly affirm the claim, not merely end in a positive phrase.
    explanation = re.sub(r"^The (?:resume|letter) states '[^']+'\s*", "", comment[:verdict.start()], flags=re.I)
    if explanation and not all(
        re.match(r"^F\d+(?:/F\d+)*\s+(?:confirms?|supports?|подтвержда\w*)\s+", part.strip(), re.I)
        for part in re.split(r";\s*|[.!]\s+", explanation)
    ):
        return False
    sources = set(re.findall(r"\bF\d+\b", comment))
    if issue.fact_id:
        sources.add(issue.fact_id)
    return bool(sources) and sources <= evidence.keys()


def review_findings(draft, review, evidence):
    matches = {match["index"]: match for match in draft["matches"]}
    texts = {
        "resume": draft["resume"],
        "letter": draft["letter"],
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
            fragments = [match.get("explanation", ""),
                         *(atom.get("reason", "") for atom in match.get("sub_checks", []))]
        elif issue.field == "proposal":
            field = FIELD_LABELS["proposal"]
            targets = [matches.get(issue.index, {})] if issue.index is not None else matches.values()
            # No quote may straddle two unrelated edits, even after whitespace normalization.
            fragments = [match.get("proposal", "") for match in targets]
        elif issue.field is not None:
            field = FIELD_LABELS[issue.field]
            fragments = [texts[issue.field]]
        else:
            reference_errors.append("Ревьюер не указал поле черновика для замечания.")
            continue
        quote = " ".join((issue.quote or "").split())
        if quote and any(quote in " ".join(text.split()) for text in fragments):
            if explicit_confirmation(issue, evidence):
                notes.append({**issue.model_dump(exclude_none=True), "issue_type": "editorial_note",
                              "reference": "explicit_confirmation"})
            else:
                blockers.append(f"{field}, «{quote}»: {issue.comment}")
        else:
            reference_errors.append(f"{field}: не найдена цитата, на которую сослался ревьюер.")
    return list(dict.fromkeys(blockers)), list(dict.fromkeys(reference_errors)), notes
