"""Immutable configurations and pinned vacancy inputs. Gold is never passed to the graph."""

import hashlib
import json
import os
from pathlib import Path

from . import vacancy_facts
from .vacancy_atoms import planned_checks


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return vacancy_facts.digest(encode(obj))


def runtime():
    # Changing prompts, models or evaluation policy invalidates earlier comparisons.
    files = sorted(Path(__file__).parent.glob("vacancy_*.py"))
    files.append(Path(__file__).with_name("models.py"))
    return {
        "code": hashlib.sha256(b"".join(file.read_bytes() for file in files)).hexdigest(),
        "writer": os.getenv("WRITER_MODEL", ""),
        "reviewer": os.getenv("REVIEWER_MODEL", ""),
        "fallback": os.getenv("SECOND_REVIEWER_MODEL", ""),
        "endpoint": digest(os.getenv("MODEL_BASE_URL", "https://openrouter.ai/api/v1")),
        "search": os.getenv("VACANCY_SEARCH_MODE", "hash"),
    }


def version(db, changes):
    config = {"runtime": runtime(), "changes": list(changes)}
    key = digest(config)
    db.execute("INSERT OR IGNORE INTO vl_versions(id,config) VALUES (?,?)", (key, encode(config)))
    return key, config


def active(db):
    row = db.execute("SELECT id,config FROM vl_versions WHERE active=1").fetchone()
    if row and (config := json.loads(row[1]))["runtime"] == runtime():
        return row[0], config
    # A new build starts with the safe default, never silently promotes stale settings.
    key, config = version(db, [])
    db.execute("UPDATE vl_versions SET active=0 WHERE active=1")
    db.execute("UPDATE vl_versions SET active=1, released=1 WHERE id=?", (key,))
    return key, config


def identity(report):
    vacancy = digest(" ".join(report["text"].casefold().split()))
    return vacancy, digest([vacancy, report["facts"]])


def register(db, report):
    if (report.get("mode") != "live" or report.get("experiment") or report.get("previous_report")
            or report.get("benchmark") or report.get("eval_result")
            or not all(report.get(k) for k in ("facts", "criteria", "text", "draft"))):
        return
    vacancy, key = identity(report)
    if db.execute("SELECT 1 FROM vl_cases WHERE id=?", (key,)).fetchone():
        return
    # Keep every resume for one posting in the same partition, even after new imports.
    row = db.execute("SELECT split FROM vl_cases WHERE vacancy=?", (vacancy,)).fetchone()
    if row:
        split = row[0]
    else:
        count = db.execute("SELECT COUNT(DISTINCT vacancy) FROM vl_cases").fetchone()[0]
        split = ("train", "dev", "test", "train", "dev", "test", "train")[count % 7]
    db.execute("INSERT INTO vl_cases(id,vacancy,split,source) VALUES(?,?,?,?)",
               (key, vacancy, split, report["id"]))


def init(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS vl_cases(
            id TEXT PRIMARY KEY, vacancy TEXT NOT NULL, split TEXT NOT NULL,
            source TEXT NOT NULL UNIQUE, gold TEXT, revision INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS vl_curations(
            id TEXT PRIMARY KEY REFERENCES vl_cases(id), plan TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS vl_versions(
            id TEXT PRIMARY KEY, config TEXT NOT NULL, active INTEGER DEFAULT 0,
            released INTEGER DEFAULT 0, created TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE UNIQUE INDEX IF NOT EXISTS vl_one_active ON vl_versions(active) WHERE active=1;
        CREATE TABLE IF NOT EXISTS vl_runs(
            id TEXT PRIMARY KEY, base TEXT NOT NULL, candidate TEXT NOT NULL, choice TEXT NOT NULL,
            dataset TEXT NOT NULL, state TEXT NOT NULL, result TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE UNIQUE INDEX IF NOT EXISTS vl_running ON vl_runs(state) WHERE state='running';
        CREATE TABLE IF NOT EXISTS vl_cache(key TEXT PRIMARY KEY, score TEXT NOT NULL);
    """)
    db.execute("UPDATE vl_runs SET state='interrupted' WHERE state='running'")
    active(db)
    for raw, in db.execute("SELECT report FROM vacancy_reports ORDER BY rowid DESC"):
        register(db, json.loads(raw))


def curate(report, plan):
    """Align a fresh lab copy with verbatim additions and exclusions. Keep source reports intact."""
    original = report["criteria"]
    removed = set()
    for item in plan["excluded"]:
        index = item["index"]
        if not 1 <= index <= len(original) or original[index-1] != item["quote"] or index in removed:
            raise ValueError("Исключение не соответствует исходному требованию.")
        removed.add(index)
    keep = [i for i in range(1, len(original)+1) if i not in removed]
    remap = {old: new for new, old in enumerate(keep, 1)}
    added = plan["added"]
    quotes = [a["quote"] for a in added]
    if (any(not q.strip() or q not in report["text"] or q in original for q in quotes)
            or len(set(quotes)) != len(quotes) or not (keep or quotes)):
        raise ValueError("Проверьте цитаты новых требований.")
    priorities = [a["priority"] for a in added]
    if set(priorities) - {"required", "preferred", "responsibility"}:
        raise ValueError("Неизвестный приоритет требования.")
    extra = {
        "criteria": quotes, "search_queries": quotes, "priorities": priorities,
        "criterion_categories": ["responsibility" if p == "responsibility" else "hard_skill" for p in priorities],
        "criterion_sub_checks": [planned_checks(q, []) for q in quotes],
        "ranked": [[] for _ in quotes],
    }
    for field, suffix in extra.items():
        values = report.get(field)
        if values:
            if len(values) != len(original):
                raise ValueError(f"Несогласованный список {field}")
            report[field] = [values[i-1] for i in keep] + suffix
    draft = report["draft"]
    draft["matches"] = [dict(m, index=remap[m["index"]]) for m in draft["matches"] if m["index"] in remap]


def dataset(db):
    rows = db.execute("""SELECT c.id,c.vacancy,c.split,c.gold,c.revision,r.report,p.plan
                         FROM vl_cases c JOIN vacancy_reports r ON c.source=r.id
                         LEFT JOIN vl_curations p ON p.id=c.id ORDER BY c.rowid""")
    cases = []
    for key, vacancy, split, raw_gold, rev, raw, raw_plan in rows:
        gold = json.loads(raw_gold) if raw_gold else None
        report = json.loads(raw)
        plan = json.loads(raw_plan) if raw_plan else {}
        if plan:
            curate(report, plan)
        cases.append(dict(id=key, vacancy=vacancy, split=split, gold=gold, revision=rev,
                          codex=bool(gold and gold[0].get("author") == "codex"),
                          report=report, plan=plan))
    return cases


def fingerprint(cases):
    return digest([(c["id"], c["split"], c["report"]["id"], c["revision"], c["gold"], c.get("plan"))
                   for c in cases if c["gold"]])
