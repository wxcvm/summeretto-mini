"""Exact structured recall with explicit abstention and source provenance."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    key: str
    value: str
    source: str

    def __post_init__(self):
        if any(not isinstance(x, str) or not x.strip() for x in (self.key, self.value, self.source)):
            raise ValueError('key, value and source must be nonempty strings')


@dataclass(frozen=True)
class Recall:
    status: str
    value: str | None
    evidence: tuple[Fact, ...]


class Memory:
    def __init__(self, facts=()):
        self._index = {}
        for fact in facts:
            self.add(fact)

    def add(self, fact):
        if not isinstance(fact, Fact):
            raise TypeError('expected Fact')
        self._index.setdefault(fact.key, set()).add(fact)

    def query(self, key):
        if not isinstance(key, str) or not key.strip():
            raise ValueError('expected nonempty key')
        evidence = tuple(sorted(self._index.get(key, ()), key=lambda f: (f.value, f.source)))
        values = {f.value for f in evidence}
        if not values:
            return Recall('missing', None, evidence)
        if len(values) > 1:
            return Recall('conflict', None, evidence)
        return Recall('found', next(iter(values)), evidence)
