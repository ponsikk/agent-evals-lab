"""Immutable snapshots of the facts used for vacancy analysis."""

import hashlib
import json
import re
from contextlib import closing
from typing import Literal

from . import storage

Experience = Literal["production", "learning", "unknown"]
EXPERIENCE_TAG = re.compile(r"^\[(production|learning|unknown)\]\s+", re.IGNORECASE)
ROLE_HEADER = re.compile(r"^(.+?)\s+·\s+(.+?)\s+\(([^()]+)\)\s+—\s+(.+)$")


def init(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS vacancy_fact_snapshots (
            id TEXT PRIMARY KEY,
            facts TEXT NOT NULL
        )
    """)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def snapshot(db, lines):
    facts = {}
    for index, line in enumerate(lines, 1):
        tag = EXPERIENCE_TAG.match(line)
        text = line[tag.end():] if tag else line
        header = ROLE_HEADER.fullmatch(text)
        employer, role, period, quote = header.groups() if header else (None, None, None, text)
        facts[f"F{index}"] = {
            "stable_id": digest(line),
            "text": line,
            "quote": quote,
            "employer": employer,
            "role": role,
            "period": period,
            "experience": tag[1].lower() if tag else "unknown",
        }
    payload = json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
    key = digest(payload)
    db.execute(
        "INSERT INTO vacancy_fact_snapshots(id,facts) VALUES (?,?) ON CONFLICT(id) DO NOTHING",
        (key, payload),
    )
    return key


def load(key):
    with closing(storage.connect()) as db:
        row = db.execute("SELECT facts FROM vacancy_fact_snapshots WHERE id=?", (key,)).fetchone()
    if row is None:
        raise ValueError("Снимок фактов не найден.")
    return json.loads(row[0])
