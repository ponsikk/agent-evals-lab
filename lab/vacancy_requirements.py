"""Prioritize explicit qualification sections before model extraction."""

import re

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
        for clause in re.split(r"\s+(?:and|и)\s+|[;•]", line, flags=re.IGNORECASE):
            clause = clause.strip()
            if 0 < len(clause) <= 450:
                yield clause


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
