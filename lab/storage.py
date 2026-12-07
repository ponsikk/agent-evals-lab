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

        db.execute(
            "CREATE TABLE IF NOT EXISTS semantic_runs (id TEXT PRIMARY KEY, report TEXT NOT NULL)"
        )
        db.execute("""CREATE TABLE IF NOT EXISTS finding_labels (
            run_id TEXT NOT NULL, finding_id TEXT NOT NULL, label TEXT NOT NULL,
            PRIMARY KEY(run_id, finding_id))""")


def label_finding(run_id, finding_id, label):
    with closing(connect()) as db, db:
        db.execute(
            """INSERT INTO finding_labels VALUES (?, ?, ?)
                      ON CONFLICT(run_id, finding_id) DO UPDATE SET label=excluded.label""",
            (run_id, finding_id, label),
        )


def finding_labels(run_id):
    with closing(connect()) as db:
        return dict(
            db.execute(
                "SELECT finding_id, label FROM finding_labels WHERE run_id=?", (run_id,)
            )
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


def save_semantic(report):
    with closing(connect()) as db, db:
        db.execute(
            "INSERT INTO semantic_runs VALUES (?,?)",
            (report["id"], json.dumps(report, ensure_ascii=False)),
        )


def latest_semantic_id():
    with closing(connect()) as db:
        row = db.execute(
            "SELECT id FROM semantic_runs ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    return row[0] if row else None


def get_semantic(key):
    with closing(connect()) as db:
        row = db.execute(
            "SELECT report FROM semantic_runs WHERE id=?", (key,)
        ).fetchone()
    return json.loads(row[0]) if row else None
