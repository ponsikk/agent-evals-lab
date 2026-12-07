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
    sections = []
    current = None
    for line in text.splitlines():
        heading = line.strip().strip("#*: ").casefold()
        kind = next((key for key, pattern in HEADINGS.items() if re.fullmatch(pattern, heading)), None)
        if kind:
            current = []
            sections.append((kind, line, current))
        elif current is not None and line.strip():
            current.append(line)

    qualifications = [
        (kind, heading, lines) for kind, heading, lines in sections
        if kind in ("required", "qualifications", "technical", "preferred") and lines
    ]
    if sum(len(lines) for _, _, lines in qualifications) < 3:
        return text
    order = {"required": 0, "qualifications": 1, "technical": 2, "preferred": 3}
    qualifications.sort(key=lambda section: order[section[0]])
    return "\n".join("\n".join([heading, *lines]) for _, heading, lines in qualifications)
