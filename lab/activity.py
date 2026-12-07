"""Shared append-only event log for the local web and estimator processes."""

import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime


def connect():
    return sqlite3.connect(os.getenv("ACTIVITY_DB", "activity.sqlite3"), timeout=10)


def init():
    with closing(connect()) as db, db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, title TEXT NOT NULL, status TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, job TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS events_job_seq ON events(job,seq);
        """)
        db.execute("BEGIN IMMEDIATE")
        if not any(column[1] == "kind" for column in db.execute("PRAGMA table_info(jobs)")):
            db.execute("ALTER TABLE jobs ADD COLUMN kind TEXT NOT NULL DEFAULT 'estimate'")


def record(db, key, actor, message, state, details=None):
    data = {
        "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "actor": actor,
        "message": message,
        "state": state,
    }
    if details is not None:
        data["details"] = details
    db.execute(
        "INSERT INTO events(job,payload) VALUES (?,?)",
        (key, json.dumps(data, ensure_ascii=False)),
    )


def begin(key, brief, *, kind="estimate", message="Бриф принят · создан журнал запуска"):
    with closing(connect()) as db, db:
        db.execute(
            "INSERT INTO jobs(id,title,status,kind) VALUES (?,?,'running',?)",
            (key, brief[:90], kind),
        )
        record(
            db,
            key,
            "FastAPI · SQLite",
            message,
            "running",
        )


def emit(key, actor, message, state="running", *, details=None):
    if not key:
        return
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT status FROM jobs WHERE id=?", (key,)).fetchone()
        if row and row[0] == "running":
            record(db, key, actor, message, state, details)
            if state != "running":
                db.execute("UPDATE jobs SET status=? WHERE id=?", (state, key))


def status(key, *, kind=None):
    with closing(connect()) as db:
        row = db.execute(
            "SELECT status FROM jobs WHERE id=? AND kind=COALESCE(?,kind)", (key, kind)
        ).fetchone()
        return row[0] if row else None


def events_after(key, cursor):
    with closing(connect()) as db:
        return db.execute(
            "SELECT seq,payload FROM events WHERE job=? AND seq>? ORDER BY seq LIMIT 200",
            (key, cursor),
        ).fetchall()


def unfinished(include_errors=False, *, kind=None):
    where = "status='running'"
    if include_errors:
        where = (
            "status IN ('running','failed','cancelled')" if kind == "vacancy"
            else "status IN ('running','failed')"
        )
    with closing(connect()) as db:
        sql = f"""SELECT id,title,status FROM jobs WHERE {where} AND kind=COALESCE(?,kind)
                  ORDER BY rowid DESC"""
        return db.execute(sql + (" LIMIT 12" if include_errors else ""), (kind,)).fetchall()
