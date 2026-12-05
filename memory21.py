"""Persistent exact-key memory with source-scoped temporal revisions."""
import sqlite3
from contextlib import closing
from memory20 import Fact, Recall


class TemporalMemory:
    def __init__(self, path):
        self.path = str(path)
        if self.path == ':memory:':
            raise ValueError('persistent database path required')
        with closing(self._connect()) as db, db:
            db.execute('''CREATE TABLE IF NOT EXISTS revisions (
                key TEXT NOT NULL, source TEXT NOT NULL, value TEXT NOT NULL,
                start INTEGER NOT NULL, stop INTEGER,
                PRIMARY KEY (key, source, start),
                CHECK (start >= 0 AND (stop IS NULL OR stop > start)))''')
            db.execute('CREATE INDEX IF NOT EXISTS recall_by_key ON revisions(key, start, stop)')

    def _connect(self):
        return sqlite3.connect(self.path, timeout=5)

    @staticmethod
    def _time(t):
        if type(t) is not int or not 0 <= t <= 2**63-1:
            raise ValueError('expected nonnegative integer UTC epoch seconds')

    def revise(self, fact, start, stop=None):
        if not isinstance(fact, Fact):
            raise TypeError('expected Fact')
        self._time(start)
        if stop is not None:
            self._time(stop)
            if stop <= start:
                raise ValueError('stop must follow start')
        with closing(self._connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT start, stop, value FROM revisions WHERE key=? AND source=? ORDER BY start DESC LIMIT 1', (fact.key, fact.source)).fetchone()
            if row:
                old_start, old_stop, old_value = row
                if start == old_start and stop == old_stop and fact.value == old_value:
                    return
                if start <= old_start:
                    raise ValueError('revision must advance source history')
                if old_stop is None or old_stop > start:
                    db.execute('UPDATE revisions SET stop=? WHERE key=? AND source=? AND start=?', (start, fact.key, fact.source, old_start))
            db.execute('INSERT INTO revisions VALUES (?, ?, ?, ?, ?)', (fact.key, fact.source, fact.value, start, stop))

    def query(self, key, at):
        self._time(at)
        if not isinstance(key, str) or not key.strip():
            raise ValueError('expected nonempty key')
        with closing(self._connect()) as db:
            rows = db.execute('SELECT key, value, source FROM revisions WHERE key=? AND start<=? AND (stop IS NULL OR stop>?) ORDER BY value, source', (key, at, at)).fetchall()
        evidence = tuple(Fact(*row) for row in rows)
        values = {f.value for f in evidence}
        if len(values) != 1:
            return Recall('conflict' if values else 'missing', None, evidence)
        return Recall('found', next(iter(values)), evidence)
