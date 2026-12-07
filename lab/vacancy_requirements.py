"""Prioritize explicit qualification sections before model extraction."""

import re
from typing import Literal

from pydantic import BaseModel, Field

from .vacancy_graph import ALIASES

Priority = Literal["required", "preferred", "responsibility"]
Category = Literal[
    "hard_skill", "experience_duration", "management", "responsibility",
    "company_domain", "work_condition",
]
CONTEXT_CATEGORIES = {"company_domain", "work_condition"}
PRIORITY_ORDER = {"required": 0, "preferred": 1, "responsibility": 2}


class Requirement(BaseModel):
    quote: str = Field(min_length=1, max_length=450)
    priority: Priority
    category: Category
    keywords: str = Field(default="", max_length=180)
    sub_checks: list[str] = Field(default_factory=list, max_length=10)


TECHNOLOGY_NAMES = {
    alias: canonical.casefold()
    for canonical, aliases in ALIASES.items()
    if canonical != "Взаимодействие агентов"
    for alias in aliases
}
TECHNOLOGY_NAMES.update({
    "aws": "aws", "amazon web services": "aws", "docker": "docker",
    "kafka": "kafka", "apache kafka": "kafka", "rabbitmq": "rabbitmq",
    "clickhouse": "clickhouse", "redis": "redis", "node.js": "node.js",
    "nodejs": "node.js", "nest.js": "nestjs", "nestjs": "nestjs",
    "javascript": "javascript", "typescript": "typescript",
})
TECHNOLOGY = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(a) for a in sorted(TECHNOLOGY_NAMES, key=len, reverse=True))
    + r")(?!\w)", re.IGNORECASE,
)
STACK_WORDS = set("""
    опыт работы с и знание знания понимание практический практическое навыки владение
    знакомство обязательно требования нужен нужны желательно devops практик практики инфраструктура стек
    experience with and knowledge of skills familiarity required preferred stack infrastructure
""".split())


def normalize_requirement(text):
    canonical = TECHNOLOGY.sub(lambda match: TECHNOLOGY_NAMES[match[0].casefold()], text.casefold())
    return " ".join(re.findall(r"\w+", canonical))


def named_technologies(text):
    return {TECHNOLOGY_NAMES[m[0].casefold()] for m in TECHNOLOGY.finditer(text)}


def technology_list(text):
    remaining_words = set(re.findall(r"\w+", TECHNOLOGY.sub(" ", text).casefold()))
    return named_technologies(text) if remaining_words <= STACK_WORDS else set()


def classify_requirements(confirmed):
    context = []
    unique = {}
    for quote, item in sorted(confirmed.items(), key=lambda pair: PRIORITY_ORDER[pair[1].priority]):
        key = (item.category, normalize_requirement(quote))
        if key in unique:
            continue
        unique[key] = (quote, item)

    candidates = []
    for quote, item in unique.values():
        if item.category in CONTEXT_CATEGORIES:
            context.append({"quote": quote, "category": item.category})
        else:
            skills = technology_list(quote) if item.category == "hard_skill" else set()
            candidates.append((quote, item, skills))

    kept = {}
    for index, (quote, item, skills) in enumerate(candidates):
        covered = skills and any(
            skills <= other_skills
            and (skills < other_skills or other_index < index)
            and PRIORITY_ORDER[other.priority] <= PRIORITY_ORDER[item.priority]
            for other_index, (_, other, other_skills) in enumerate(candidates)
        )
        if not covered:
            kept[quote] = item
    return kept, context

HEADINGS = {
    "required": r"required|minimum qualifications|must.haves?|обязательные требования|обязательно",
    "preferred": r"preferred|preferred qualifications|nice.to.haves?|желательно|будет плюсом",
    "qualifications": r"qualifications(?: (?:/|&|and) experience)?|requirements|требования|квалификация и опыт",
    "technical": r"technical (?:capabilities|skills|requirements)|технические требования",
    "responsibilities": r"(?:core |key )?responsibilities(?: and success metrics)?|обязанности|задачи",
    "other": r".*competencies|about (?:us|you|the company)|benefits|what we offer|о компании|условия",
}


def qualification_source(text):
    preamble = []
    sections = [("preamble", preamble)]
    current = preamble
    for line in text.splitlines():
        heading = line.strip().strip("#*: ").casefold()
        kind = next(
            (key for key, pattern in HEADINGS.items() if re.fullmatch(pattern, heading)), None
        )
        if kind:
            current = [line]
            sections.append((kind, current))
        else:
            current.append(line)
    order = {
        "required": 0, "technical": 1, "qualifications": 2,
        "responsibilities": 3, "preferred": 4, "preamble": 5, "other": 6,
    }
    if len(sections) == 1:
        return text
    sections.sort(key=lambda section: order[section[0]])
    return "\n\n".join("\n".join(lines).strip() for _, lines in sections if any(lines))


REQUIRED_LABEL = re.compile(
    rf"(?:^|(?<=[.!?])\s+)({HEADINGS['required']})\s*:\s*(.*)$", re.IGNORECASE
)


def explicit_required_clauses(text):
    """Yield short source spans only within explicitly required blocks."""
    required_block = False
    for raw in text.splitlines():
        line = raw.strip().lstrip("#*-• ")
        marker = REQUIRED_LABEL.search(line)
        if marker:
            required_block = not marker[2]
            # An inline label scopes only its first sentence.
            line = re.split(r"(?<=[.!?])\s+", marker[2], maxsplit=1)[0]
        else:
            heading = line.rstrip(": ").casefold()
            kind = next(
                (kind for kind, pattern in HEADINGS.items() if re.fullmatch(pattern, heading)), None
            )
            if kind:
                required_block = kind == "required"
                continue
            if not required_block:
                continue
        clauses = [line] if technology_list(line) else re.split(
            r"\s+(?:and|и)\s+|[;•]", line, flags=re.IGNORECASE,
        )
        for clause in clauses:
            clause = clause.strip()
            if 0 < len(clause) <= 450:
                yield clause


PREFERRED_EXPERIENCE = re.compile(
    r"(?:^[ \t]*[-*•]?[ \t]*|(?<=[.!?;])[ \t]+)"
    r"((?:опыт|(?:prior[ \t]+)?experience)\b(?:(?![.!?][ \t])[^\r\n!?;]){1,400}?"
    r"[ \t]+(?:будет (?:плюсом|преимуществом)|is (?:a plus|preferred)|would be a plus)\b[.!?]?)",
    re.IGNORECASE | re.MULTILINE,
)


def explicit_preferred_experience(text):
    return [match[1] for match in PREFERRED_EXPERIENCE.finditer(text)]


API_DESIGN = re.compile(
    r"проектировани[еяю](?:\s+\w+){0,2}\s+API\b"
    r"|\bdesign(?:ing)?(?:\s+\w+){0,2}\s+APIs?\b|\bAPI design\b",
    re.IGNORECASE,
)
API_DESIGN_ACTION = re.compile(
    r"\b(?:спроектировал[аи]?|проектировал[аи]?|designed)(?:\s+\w+){0,3}\s+APIs?\b"
    r"|\bконтракт(?:ы|ов)?(?:\s+\w+){0,2}\s+API\b|\bAPI contracts?\b",
    re.IGNORECASE,
)
