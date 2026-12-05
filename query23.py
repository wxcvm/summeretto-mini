"""Bounded Chinese query grammar over explicitly registered aliases."""
import json
import re
import unicodedata
from dataclasses import dataclass
from memory20 import Fact

PATTERNS = tuple(re.compile(p) for p in (
    r'(?:请问|请告诉我)?(.+?)是什么',
    r'(?:请问)?(.+?)是多少',
    r'(?:请问)?(.+?)的值是什么',
    r'(?:查询|查一下|告诉我)(.+)',
))


def normalize(text):
    if not isinstance(text, str) or len(text) > 256:
        raise ValueError('expected string of at most 256 characters')
    return unicodedata.normalize('NFKC', text).strip().casefold()


@dataclass(frozen=True)
class Reply:
    status: str
    key: str | None
    value: str | None
    evidence: tuple[Fact, ...]
    candidates: tuple[str, ...]
    text: str


class QueryEngine:
    def __init__(self, memory, aliases):
        self.memory = memory
        self.index = {}
        for key, names in aliases.items():
            if not isinstance(key, str) or not key.strip() or isinstance(names, str):
                raise ValueError('invalid alias registry')
            for name in names:
                alias = normalize(name)
                if not alias or any(c in alias for c in '?;。!\n\r,，、'):
                    raise ValueError('invalid alias')
                self.index.setdefault(alias, set()).add(key)

    def ask(self, question, at):
        q = normalize(question).removesuffix('?').strip()
        def empty(status, text, candidates=()):
            return Reply(status, None, None, (), candidates, text)
        if not q or any(c in q for c in '?;。!\n\r,，、'):
            return empty('unsupported', '暂不支持这种查询。')
        names = {m.group(1).strip() for p in PATTERNS if (m := p.fullmatch(q))}
        if not names:
            return empty('unsupported', '暂不支持这种查询。')
        keys = tuple(sorted({k for n in names for k in self.index.get(n, ())}))
        if not keys:
            return empty('unknown_alias', '没有匹配的知识条目。')
        if len(keys) != 1:
            return empty('ambiguous', '存在多个匹配条目，请明确查询对象。', keys)
        key = keys[0]
        r = self.memory.query(key, at)
        text = {'missing':'没有有效记录。', 'conflict':'有效记录存在冲突。'}.get(r.status)
        if r.status == 'found':
            text = '记录值：' + json.dumps(r.value, ensure_ascii=False)
        return Reply(r.status, key, r.value, r.evidence, keys, text)
