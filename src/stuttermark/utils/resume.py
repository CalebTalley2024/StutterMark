"""Persist completed work units so an interrupted job can replay them."""

import hashlib
import json
import sqlite3
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def adapter_revision(path):
    if path is None:
        return None
    root = Path(path)
    return [str(root.resolve()), [
        (p.name, p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.glob("adapter_*")) if p.is_file()
    ]]


class Journal:
    """SQLite commit per completed batch; separate namespaces for incompatible runs."""

    def __init__(self, path, spec, *, read_only=False):
        path = Path(path)
        self.prefix = digest(spec)
        if read_only:
            self.db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS journal (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def get(self, key):
        row = self.db.execute("SELECT value FROM journal WHERE key=?", (self.prefix + digest(key),)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        self.put_many([(key, value)])

    def put_many(self, entries):
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO journal VALUES (?, ?)",
                ((self.prefix + digest(key), json.dumps(value)) for key, value in entries),
            )
