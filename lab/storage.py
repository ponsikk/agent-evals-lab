import json
import os
import sqlite3
from contextlib import closing


def connect():
    return sqlite3.connect(os.environ.get("LAB_DB", "lab.sqlite3"), timeout=15)


def init():
    with closing(connect()) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, created TEXT NOT NULL, title TEXT NOT NULL, result TEXT NOT NULL)"
        )


def save(s):
    with closing(connect()) as db, db:
        db.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?)",
            (
                s["run_id"],
                s["created"],
                s["spec"]["title"],
                json.dumps(s, ensure_ascii=False),
            ),
        )


def recent():
    with closing(connect()) as db:
        return db.execute(
            "SELECT id, created, title FROM runs ORDER BY created DESC LIMIT 12"
        ).fetchall()


def get(key):
    with closing(connect()) as db:
        row = db.execute("SELECT result FROM runs WHERE id=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None
