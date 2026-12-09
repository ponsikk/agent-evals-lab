"""Atomic evidence checks and deterministic aggregate statuses."""

import re
from typing import Literal

from pydantic import BaseModel, Field

from .vacancy_requirements import (
    API_DESIGN, API_DESIGN_ACTION, TECHNOLOGY, named_technologies,
    normalize_requirement, technology_list,
)

AtomicStatus = Literal["confirmed", "missing", "needs_clarification"]
ALTERNATIVE = re.compile(r"\b(?:или|or)\b", re.IGNORECASE)
ALTERNATIVE_FOLLOWUP = re.compile(
    r"\b(?:или\s+(?:их\s+)?аналогами|or\s+(?:equivalents?|(?:equivalent|similar)\s+tools?))"
    r"(?P<join>\s*,?\s+(?:и|and)\s+)(?=\w)",
    re.IGNORECASE,
)
DURATION = re.compile(
    r"(?:от\s+|не менее\s+|минимум\s+|at least\s+)?\d+\s*\+?\s+(?:лет|год(?:а|ов)?|years?|месяц(?:а|ев)?|months?)\b",
    re.IGNORECASE,
)
CONTEXT = re.compile(r"\b(?:коммерческ\w+|промышленн\w+|commercial|production)\b", re.IGNORECASE)


DIRECT_USE = re.compile(
    r"^\s*(?:\[[^\]\n]+\]\s*)?(?:(?:я|i)\s+)?"
    r"(?:(?:\d+|один|два|три|четыре|пять|несколько)\s+(?:лет|год(?:а|ов)?|месяц(?:а|ев)?)\s+)?"
    r"(?:использовал[аи]?|работал[аи]?\s+с|used|worked with|"
    r"(?:разрабатывал[аи]?|разработал[аи]?|писал[аи]?)\s+[^.!?,;:\n]{1,90}?\s+на)\s+",
    re.IGNORECASE,
)
NON_AFFIRMATIVE = re.compile(
    r"\?|\b(?:не|нет|без|планировал[аи]?|возможно|not|never|without|would|could|might)\b",
    re.IGNORECASE,
)


class SubCheck(BaseModel):
    check: str = Field(min_length=1, max_length=450)
    status: AtomicStatus
    fact_id: str | None = None
    reason: str = ""


class AtomicMatch(BaseModel):
    index: int
    sub_checks: list[SubCheck]
    explanation: str
    proposal: str = ""
    proposal_fact: str = ""


class AtomicDraft(BaseModel):
    matches: list[AtomicMatch]
    resume: str = Field(min_length=1)
    letter: str = Field(min_length=1)


def planned_checks(quote, proposals):
    if ALTERNATIVE.search(quote):
        followup = ALTERNATIVE_FOLLOWUP.search(quote)
        if followup:
            return [quote[:followup.start("join")], quote[followup.end():]]
        return [quote]
    parent = normalize_requirement(quote)
    original = f" {parent} "
    checks = {}
    for proposal in proposals:
        key = normalize_requirement(proposal)
        if key and f" {key} " in original:
            mentions = TECHNOLOGY.findall(proposal) if technology_list(proposal) else []
            for part in mentions or [proposal.strip()]:
                checks.setdefault(normalize_requirement(part), part)
    if technology_list(quote):
        for match in TECHNOLOGY.finditer(quote):
            checks.setdefault(normalize_requirement(match[0]), match[0])
    if not checks:
        checks[parent] = quote
    has_separate_checks = any(key != parent for key in checks)
    for pattern in (DURATION, CONTEXT):
        for match in pattern.finditer(quote):
            if not any(
                f" {normalize_requirement(match[0])} " in f" {key} " and key != parent
                for key in checks
            ):
                checks.setdefault(normalize_requirement(match[0]), match[0])

    # Drop the compound parent when separate checks are available.
    if has_separate_checks:
        checks.pop(parent, None)
    return list(checks.values()) or [quote]


def direct_usage_fact(check, facts):
    if not TECHNOLOGY.fullmatch(check):
        return None
    skill = normalize_requirement(check)
    for fact_id, fact in facts.items():
        for sentence in re.split(r"(?<=[.!?;])\s+|\n", fact):
            use = DIRECT_USE.match(sentence)
            if use is None or NON_AFFIRMATIVE.search(sentence) or ALTERNATIVE.search(sentence):
                continue
            mention = TECHNOLOGY.match(sentence, use.end())
            if mention and normalize_requirement(mention[0]) == skill:
                return fact_id
    return None


def normalize_checks(expected, reported, facts, criterion, language):
    by_check = {}
    for item in reported:
        key = normalize_requirement(item.check)
        if key in by_check and by_check[key] != item:
            by_check[key] = None
        else:
            by_check[key] = item
    resolved = []
    corrected = []
    for check in expected:
        atom = by_check.get(normalize_requirement(check))
        if atom is None:
            resolved.append(SubCheck(check=check, status="needs_clarification"))
            continue
        if atom.status != "confirmed" and (fact_id := direct_usage_fact(check, facts)):
            reason = (
                "Исходный факт прямо описывает применение технологии."
                if language == "ru" else "The cited fact directly describes use of this technology."
            )
            accepted = SubCheck(check=check, status="confirmed", fact_id=fact_id, reason=reason)
            resolved.append(accepted)
            corrected.append(accepted)
            continue
        if atom.status == "confirmed":
            evidence = facts.get(atom.fact_id)
            if not evidence:
                resolved.append(SubCheck(check=check, status="needs_clarification"))
                continue
            if technology_list(check) - named_technologies(evidence):
                reason = (
                    "В указанном факте нет этой технологии."
                    if language == "ru" else "The cited fact does not mention this technology."
                )
                resolved.append(SubCheck(check=check, status="needs_clarification", reason=reason))
                continue
            design = API_DESIGN.search(check) or (
                API_DESIGN.search(criterion) and re.search(r"проектирован|design", check, re.IGNORECASE)
            )
            if design and not (API_DESIGN.search(evidence) or API_DESIGN_ACTION.search(evidence)):
                reason = (
                    "Проектирование API отдельно не подтверждено."
                    if language == "ru" else "API design is not explicitly documented."
                )
                resolved.append(SubCheck(check=check, status="needs_clarification", reason=reason))
                continue
        resolved.append(atom.model_copy(update={
            "check": check,
            "fact_id": atom.fact_id if atom.status == "confirmed" else None,
        }))
    return resolved, corrected
