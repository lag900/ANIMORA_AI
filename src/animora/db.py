"""SQLite persistence with versioned SQL migrations."""
from __future__ import annotations
import sqlite3, uuid, datetime as dt
from importlib import resources

def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()

def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"

def connect(path: str = ":memory:") -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    migrate(con)
    return con

def migrate(con: sqlite3.Connection) -> list[str]:
    con.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at TEXT)")
    done = {r[0] for r in con.execute("SELECT name FROM schema_migrations")}
    applied = []
    files = sorted((p for p in resources.files("animora.migrations").iterdir() if p.name.endswith(".sql")),
                   key=lambda p: p.name)
    for p in files:
        if p.name in done:
            continue
        con.executescript(p.read_text())
        con.execute("INSERT INTO schema_migrations VALUES (?,?)", (p.name, now()))
        con.commit()
        applied.append(p.name)
    return applied

def create_project(con, name: str) -> str:
    pid = new_id("proj")
    con.execute("INSERT INTO projects VALUES (?,?,?)", (pid, name, now()))
    con.commit()
    return pid
