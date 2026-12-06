#!/usr/bin/env python3
"""Deterministic synthetic curriculum generator for the teacher/deepseek experiment.

Pure Python standard library, no network, no third-party data.

The dataset is split into ``train`` / ``val`` / ``test`` JSONL files plus a
``manifest.json`` (hashes, counts, token statistics) and a human readable
``README.md``.  Everything is synthetic: templates and vocabularies below were
written for this project, no external corpus text is used.

Encoding contract (matches ``summeretto-mini/model.py`` ``UnicodeHybrid`` and
``summeretto-mini/tokenizer.py`` ``ByteBPE``):

* ASCII runs are encoded with byte-level BPE (vocab 1..258 bytes + merges).
* A non-ASCII character is a single token only when it is one of the 682 Han
  characters stored in the sprint05 tokenizer's ``chars`` list; anything else
  degrades to one token per UTF-8 byte.  Therefore *every* non-ASCII character
  appearing in the corpus must be whitelisted and the generator hard-fails
  otherwise.

Sample schema::

    {"id": "...", "domain": "math|code|zh|logic", "task": "math.add", ...,
     "prompt": "...", "target": "...", "meta": {...}}

Prompt/target conventions (fixed with the trainer owner):

* ``math.*``, ``zh.*``, ``logic.*`` and ``code.eval`` prompts end with ``"\\nA:"``.
* ``code.complete`` prompts are a raw Python prefix that ends with indentation;
  ``target`` is the completion line (ending with ``"\\n"``); ``meta.prompt_src``
  and ``meta.func_src`` allow ``ast`` verification.
* ``token_count = len(encode(prompt)) + len(encode(target)) + 2 <= 170``
  (context 192, BOS/EOS included).

Split isolation:

* ``test`` is generated first from its own RNG stream and is frozen (its hash is
  recorded in ``manifest.json``; tests compare the file hash against it).
* ``train``/``val`` never contain a test instance key nor a test prompt+target
  text (enforced while generating and re-checked in ``tests/test_no_leakage.py``).
* Every task partitions its instance space by stable SHA-256 buckets
  (``test``/``val``/``train`` ranges) or by split-private vocabularies
  (names / function names / pairs), so the underlying instances are disjoint
  as well, not just the rendered strings.

Usage::

    python3 src/gen_curriculum.py              # (re)generate data/
    python3 src/gen_curriculum.py --check      # verify data/ is reproducible
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths / constants
# --------------------------------------------------------------------------- #

HERE = Path(__file__).resolve().parent          # teacher_deepseek/src
PROJECT = HERE.parent                           # teacher_deepseek
MINI = PROJECT.parent                           # summeretto-mini
WORKSPACE = MINI.parent                         # /root/workspace
DATA_DIR = PROJECT / "data"
DEFAULT_TOKENIZER = WORKSPACE / "work" / "baseline" / "tokenizer_sprint05.json"

MAX_TOKENS = 170
BOS_ID = 1
EOS_ID = 2

SEEDS = {"test": 0x5EED_2077, "val": 0xC0FF_EE13, "train": 0x5EED_0042}
SPLIT_ORDER = ("test", "val", "train")          # generation priority: frozen test first

# domain/task ordering used for the final JSONL layout
DOMAIN_ORDER = ["math", "code", "zh", "logic"]
TASK_ORDER = [
    "math.add", "math.sub", "math.mul", "math.cmp", "math.missing", "math.mixed",
    "code.complete", "code.eval",
    "zh.reading", "zh.synonym", "zh.antonym", "zh.senttype",
    "logic.seq", "logic.syllogism", "logic.transitive", "logic.rank",
]

# task -> (test bucket %, val bucket %) for instance spaces that are partitioned
# by hashing the instance key.  ``None`` means "accept all": those tasks build
# their instances from split-private vocabularies, so they cannot overlap.
BUCKET_PLANS = {
    "math.add": (8, 8),
    "math.sub": (8, 8),
    "math.mul": (22, 10),
    "math.cmp": (8, 8),
    "math.missing": (8, 8),
    "math.mixed": (8, 8),
}

# Train / val / test target sizes (before dedupe; generation asserts these are
# reachable).  Kept in one place so the split sizes are auditable.
COUNTS = {
    "math.add":       {"train": 450, "val": 40, "test": 60},
    "math.sub":       {"train": 400, "val": 40, "test": 60},
    "math.mul":       {"train": 200, "val": 30, "test": 60},
    "math.cmp":       {"train": 400, "val": 40, "test": 60},
    "math.missing":   {"train": 400, "val": 40, "test": 60},
    "math.mixed":     {"train": 400, "val": 40, "test": 60},
    "code.complete":  {"train": 1100, "val": 100, "test": 170},
    "code.eval":      {"train": 1100, "val": 100, "test": 170},
    "zh.reading":     {"train": 1000, "val": 100, "test": 85},
    "zh.synonym":     {"train": 400, "val": 60, "test": 85},
    "zh.antonym":     {"train": 400, "val": 60, "test": 85},
    "zh.senttype":    {"train": 300, "val": 60, "test": 85},
    "logic.seq":      {"train": 800, "val": 60, "test": 85},
    "logic.syllogism": {"train": 550, "val": 50, "test": 85},
    "logic.transitive": {"train": 600, "val": 50, "test": 85},
    "logic.rank":     {"train": 550, "val": 60, "test": 85},
}

# --------------------------------------------------------------------------- #
# Tokenizer (faithful re-implementation of tokenizer.py ByteBPE + model.py
# UnicodeHybrid; both are standard-library only)
# --------------------------------------------------------------------------- #

_PIECE_RE = re.compile(r"[0-9]|[^\W\d_]+|[ \t]+|[^\w\s]|[\s_]|.", re.DOTALL)


def pieces(text):
    return _PIECE_RE.findall(text)


class ByteBPE:
    """Byte-level BPE, identical semantics to ``tokenizer.py``."""

    def __init__(self, merges=()):
        self.merges = [tuple(p) for p in merges]
        self.parts = [b"", b"", b""] + [bytes([i]) for i in range(256)]
        self.rank = {}
        for i, (a, b) in enumerate(self.merges, 259):
            if not 3 <= a < i or not 3 <= b < i or (a, b) in self.rank:
                raise ValueError("Invalid merge")
            self.parts.append(self.parts[a] + self.parts[b])
            self.rank[a, b] = i

    @property
    def vocab(self):
        return len(self.parts)

    @staticmethod
    def _merge(seq, pair, new):
        out = []
        i = 0
        while i < len(seq):
            if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
                out.append(new)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return out

    def _encode_piece(self, text):
        s = [b + 3 for b in text.encode("utf-8")]
        while len(s) > 1:
            candidates = [(self.rank[p], p) for p in zip(s, s[1:]) if p in self.rank]
            if not candidates:
                break
            new, pair = min(candidates)
            s = self._merge(s, pair, new)
        return s

    def encode(self, text, bos=False, eos=False):
        s = [i for part in pieces(text) for i in self._encode_piece(part)]
        return ([BOS_ID] if bos else []) + s + ([EOS_ID] if eos else [])

    def decode(self, ids):
        return b"".join(self.parts[i] for i in ids).decode("utf-8", errors="replace")


class HybridTokenizer:
    """``UnicodeHybrid`` from model.py: ASCII via BPE, whitelisted Han as ids."""

    def __init__(self, chars, merges, meta=None):
        self.chars = list(chars)
        self.bpe = ByteBPE(merges)
        self.offset = self.bpe.vocab
        self.ids = {c: i + self.offset for i, c in enumerate(self.chars)}
        self.vocab = self.offset + len(self.chars)
        self.meta = dict(meta or {})

    def encode(self, s, bos=False, eos=False):
        a = [BOS_ID] if bos else []
        for chunk in re.findall(r"[\x00-\x7f]+|[^\x00-\x7f]", s):
            if chunk.isascii():
                a.extend(self.bpe.encode(chunk))
            else:
                a.extend([self.ids[chunk]] if chunk in self.ids
                         else [v + 3 for v in chunk.encode("utf-8")])
        if eos:
            a.append(EOS_ID)
        return a

    def n_tokens(self, s):
        return len(self.encode(s))


def load_tokenizer(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    tok = HybridTokenizer(raw["chars"], raw["merges"], raw)
    tok.path = Path(path)
    return tok


# --------------------------------------------------------------------------- #
# Deterministic RNG (splitmix64) + stable hashing.  Independent of the Python
# version's random module implementation, so reruns are byte-identical.
# --------------------------------------------------------------------------- #

_M64 = (1 << 64) - 1


class RNG:
    __slots__ = ("state",)

    def __init__(self, seed):
        self.state = (seed ^ 0xA0761D6478BD642F) & _M64

    def u64(self):
        z = self.state = (self.state + 0x9E3779B97F4A7C15) & _M64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
        return z ^ (z >> 31)

    def randrange(self, n):
        return self.u64() % n

    def randint(self, a, b):
        """Inclusive on both ends."""
        return a + self.randrange(b - a + 1)

    def choice(self, seq):
        return seq[self.randrange(len(seq))]

    def chance(self, num, den=100):
        return self.randrange(den) < num

    def shuffle(self, seq):
        for i in range(len(seq) - 1, 0, -1):
            j = self.randrange(i + 1)
            seq[i], seq[j] = seq[j], seq[i]
        return seq

    def sample(self, seq, k):
        pool = list(seq)
        self.shuffle(pool)
        return pool[:k]

    def distinct(self, pool, k):
        """k distinct elements of ``pool`` (raises if impossible)."""
        if k > len(pool):
            raise ValueError("cannot draw %d distinct from %d" % (k, len(pool)))
        return self.sample(pool, k)


def sha256_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_int(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def bucket_of(key, modulo=100):
    return stable_int("bucket|" + key) % modulo


def task_seed(split, task):
    return (SEEDS[split] ^ stable_int("seed|" + split + "|" + task)) & _M64


# --------------------------------------------------------------------------- #
# Split-private vocabularies (all Han characters are in the 682-char whitelist)
# --------------------------------------------------------------------------- #

NAMES_CN = {
    "train": ["小明", "小白", "小光", "小安", "小山"],
    "val": ["小雨", "小星", "小木"],
    "test": ["小风", "小海", "小河", "小书"],
}
NAMES_EN = {
    "train": ["Ann", "Bob", "Cy", "Dan", "Eve", "Gil"],
    "val": ["Fay", "Hal", "Ida"],
    "test": ["Jon", "Kim", "Lin", "Max"],
}
# zh reading objects / places / times
ANIMAL_OBJECTS = {"猫", "狗", "鸟"}


def measure(obj):
    """Classifier: 只 for animals (whitelisted), 个 otherwise."""
    return "只" if obj in ANIMAL_OBJECTS else "个"


OBJECTS = {
    "train": ["球", "书", "笔", "杯", "伞"],
    "val": ["车", "船", "狗"],
    "test": ["猫", "鸟", "灯", "树"],
}
PLACES = {
    "train": ["山上", "湖边", "公园", "院子"],
    "val": ["河边", "家里"],
    "test": ["海边", "树下", "桥上"],
}
TIMES = {
    "train": ["早上", "晚上"],
    "val": ["今天", "明天"],
    "test": ["昨天", "现在"],
}
# synonym / antonym pairs (single Han characters, whitelist verified)
SYNONYMS = [
    ("看", "见"), ("关", "闭"), ("走", "行"), ("买", "购"), ("读", "阅"),
    ("选", "择"), ("找", "寻"), ("换", "改"), ("停", "止"), ("回", "返"),
    ("记", "录"), ("想", "思"), ("亮", "明"), ("净", "洁"), ("用", "使"),
    ("送", "递"),
]
ANTONYMS = [
    ("大", "小"), ("多", "少"), ("长", "短"), ("冷", "热"), ("早", "晚"),
    ("前", "后"), ("上", "下"), ("来", "去"), ("开", "关"), ("加", "减"),
    ("升", "降"), ("进", "出"), ("里", "外"), ("湿", "干"), ("满", "空"),
    ("动", "静"),
]
SYN_BY_SPLIT = {"train": SYNONYMS[:10], "val": SYNONYMS[10:13], "test": SYNONYMS[13:]}
ANT_BY_SPLIT = {"train": ANTONYMS[:10], "val": ANTONYMS[10:13], "test": ANTONYMS[13:]}

# logic: Chinese class hierarchy pairs (subset relations, sense plausible)
CN_SYL_PAIRS = [
    ("猫", "动物"), ("狗", "动物"), ("鸟", "动物"), ("树", "植物"),
    ("学生", "人"), ("老师", "人"), ("动物", "物"), ("植物", "物"),
    ("人", "物"), ("书", "物"), ("车", "物"), ("船", "物"),
    ("球", "物"), ("笔", "物"),
]
# (plural class, singular member, plural superclass, singular superclass)
EN_SYL_PAIRS = [
    ("cats", "cat", "animals", "animal"),
    ("dogs", "dog", "animals", "animal"),
    ("birds", "bird", "animals", "animal"),
    ("trees", "tree", "plants", "plant"),
    ("students", "student", "humans", "human"),
    ("teachers", "teacher", "humans", "human"),
    ("animals", "animal", "things", "thing"),
    ("plants", "plant", "things", "thing"),
    ("books", "book", "things", "thing"),
    ("cars", "car", "things", "thing"),
    ("boats", "boat", "things", "thing"),
    ("rivers", "river", "things", "thing"),
]
CN_REL = ["大", "多", "长", "早"]
EN_REL = [("taller", "tall"), ("older", "old"), ("bigger", "big"),
          ("longer", "long"), ("faster", "fast"), ("richer", "rich")]

# code: split-private function names (identifiers are ASCII, text overlap is
# impossible across splits because the name is embedded in prompt and target)
FUNC_NAMES = {
    "train": ["add_t", "sub_t", "mul_t", "div_t", "mod_t", "cmp_t", "mix_t", "pick_t"],
    "val": ["add_v", "sub_v", "mul_v", "mod_v"],
    "test": ["add_x", "sub_x", "mul_x", "mod_x"],
}
OP_WORDS = [("+", "相加"), ("-", "相减"), ("*", "相乘"), ("//", "相除取整"), ("%", "取余")]
CMP_WORDS = [(">", "大于"), ("<", "小于"), ("==", "等于"), (">=", "大于等于"), ("!=", "不等于")]
EN_CMP = [">", "<", "==", ">=", "!=", "!="]
STR_SUFFIXES = ["!", "!!", "-ok", "?", ".", "!"]

# --------------------------------------------------------------------------- #
# Validation helpers (hard failures during generation)
# --------------------------------------------------------------------------- #

_WHITELIST = None          # set of allowed non-ASCII characters


def set_whitelist(chars):
    global _WHITELIST
    _WHITELIST = set(chars)


def assert_text_ok(prompt, target, where):
    """Every non-ASCII character must be a whitelisted tokenizer character."""
    for text in (prompt, target):
        for ch in text:
            if ord(ch) > 127 and ch not in _WHITELIST:
                raise AssertionError(
                    "%s: non-whitelisted character %r (U+%04X) in %r"
                    % (where, ch, ord(ch), text[:80])
                )


# --------------------------------------------------------------------------- #
# Split stores, task registry and the generation driver
# --------------------------------------------------------------------------- #

class SplitStore:
    def __init__(self, name):
        self.name = name
        self.samples = []
        self.keys = set()       # instance keys (cross-task, cross-split uniqueness)
        self.texts = set()      # prompt + "\x00" + target
        self.seq = 0

    def add(self, task, prompt, target, meta):
        self.samples.append({
            "domain": task.domain,
            "task": task.name,
            "prompt": prompt,
            "target": target,
            "meta": meta,
            "_seq": self.seq,
        })
        self.seq += 1


STORES = {name: SplitStore(name) for name in SPLIT_ORDER}
_TOK = None


def bucket_ok(task_name, split, key):
    plan = BUCKET_PLANS.get(task_name)
    if plan is None:
        return True
    test_pct, val_pct = plan
    b = bucket_of(key)
    if split == "test":
        return b < test_pct
    if split == "val":
        return test_pct <= b < test_pct + val_pct
    return b >= test_pct + val_pct


def token_cost(prompt, target):
    """Exact cost as used by the trainer: encode(prompt)+encode(target)+2."""
    return _TOK.n_tokens(prompt) + _TOK.n_tokens(target) + 2


class Task:
    name = ""
    domain = ""

    def make(self, rng, split):
        raise NotImplementedError

    def dedupe_key(self, inst):
        return json.dumps(inst, sort_keys=True, ensure_ascii=False)

    def bucket_key(self, inst):
        return self.dedupe_key(inst)

    def render(self, inst):
        """Return ``(prompt, target)``; must be pure and assert its own answer."""
        raise NotImplementedError

    def meta(self, inst):
        return {}


TASKS = []


def register(cls):
    if not cls.name or not cls.domain:
        raise ValueError("task class needs name/domain")
    TASKS.append(cls)
    return cls


def run_task(cls, store, rng, want):
    others = [s for name, s in STORES.items() if name != store.name]
    task = cls()
    out = []
    tries = 0
    limit = want * 400 + 20000
    while len(out) < want and tries < limit:
        tries += 1
        inst = task.make(rng, store.name)
        if inst is None:
            continue
        dkey = task.dedupe_key(inst)
        bkey = task.bucket_key(inst)
        if dkey in store.keys:
            continue
        if any(dkey in other.keys for other in others):
            continue
        if not bucket_ok(cls.name, store.name, bkey):
            continue
        prompt, target = task.render(inst)
        text = prompt + "\x00" + target
        if text in store.texts or any(text in other.texts for other in others):
            continue
        assert_text_ok(prompt, target, "%s/%s" % (store.name, cls.name))
        if cls.name == "code.complete":
            if not prompt.endswith("    ") or not target.endswith("\n"):
                raise AssertionError("%s/%s: bad code.complete prompt/target shape"
                                     % (store.name, cls.name))
        else:
            if not prompt.endswith("\nA:"):
                raise AssertionError("%s/%s: prompt must end with '\\nA:': %r"
                                     % (store.name, cls.name, prompt[-20:]))
        cost = token_cost(prompt, target)
        if cost > MAX_TOKENS:
            raise AssertionError(
                "%s/%s: %d tokens > %d for %r"
                % (store.name, cls.name, cost, MAX_TOKENS, prompt[:100])
            )
        store.keys.add(dkey)
        store.texts.add(text)
        store.add(task, prompt, target, task.meta(inst))
        out.append(dkey)
    if len(out) != want:
        raise AssertionError(
            "%s/%s: only produced %d/%d samples (instance space exhausted)"
            % (store.name, cls.name, len(out), want)
        )
    return out


def generate_all(tok):
    global _TOK
    _TOK = tok
    for name in SPLIT_ORDER:
        STORES[name] = SplitStore(name)
    # test first: frozen set has priority over train/val filtering
    for split in SPLIT_ORDER:
        for cls in TASKS:
            want = COUNTS[cls.name][split]
            if want <= 0:
                continue
            run_task(cls, STORES[split], RNG(task_seed(split, cls.name)), want)


# --------------------------------------------------------------------------- #
# MATH
# --------------------------------------------------------------------------- #

ADD_TEMPLATES = [
    ("What is {a} + {b}?\nA:", "{v}"),
    ("{a} + {b} =\nA:", "{v}"),
    ("计算: {a} + {b}\nA:", "{v}"),
    ("{a}加{b}等于多少?\nA:", "{v}"),
    ("What is the sum of {a} and {b}?\nA:", "{v}"),
]


@register
class MathAdd(Task):
    name = "math.add"
    domain = "math"

    def make(self, rng, split):
        scale = rng.choice([10, 100, 100, 1000])
        return {"a": rng.randrange(scale), "b": rng.randrange(scale),
                "tmpl": rng.randrange(len(ADD_TEMPLATES))}

    def dedupe_key(self, inst):
        return "add:%d:%d" % (inst["a"], inst["b"])

    def bucket_key(self, inst):
        return "add:%d:%d" % (inst["a"], inst["b"])

    def render(self, inst):
        a, b = inst["a"], inst["b"]
        v = a + b
        prompt, target = ADD_TEMPLATES[inst["tmpl"]]
        return prompt.format(a=a, b=b), target.format(v=v)

    def meta(self, inst):
        return {"expr": "%d + %d" % (inst["a"], inst["b"]), "answer": str(inst["a"] + inst["b"])}


SUB_TEMPLATES = [
    ("What is {a} - {b}?\nA:", "{v}"),
    ("{a} - {b} =\nA:", "{v}"),
    ("计算: {a} - {b}\nA:", "{v}"),
    ("{a}减{b}等于多少?\nA:", "{v}"),
]


@register
class MathSub(Task):
    name = "math.sub"
    domain = "math"

    def make(self, rng, split):
        a = rng.randrange(1000)
        b = rng.randrange(a + 1)
        return {"a": a, "b": b, "tmpl": rng.randrange(len(SUB_TEMPLATES))}

    def dedupe_key(self, inst):
        return "sub:%d:%d" % (inst["a"], inst["b"])

    def bucket_key(self, inst):
        return "sub:%d:%d" % (inst["a"], inst["b"])

    def render(self, inst):
        a, b = inst["a"], inst["b"]
        prompt, target = SUB_TEMPLATES[inst["tmpl"]]
        return prompt.format(a=a, b=b), target.format(v=a - b)

    def meta(self, inst):
        return {"expr": "%d - %d" % (inst["a"], inst["b"]), "answer": str(inst["a"] - inst["b"])}


MUL_TEMPLATES = [
    ("What is {a} * {b}?\nA:", "{v}"),
    ("{a} * {b} =\nA:", "{v}"),
    ("{a}乘{b}等于多少?\nA:", "{v}"),
    ("计算: {a} 乘 {b}\nA:", "{v}"),
]


@register
class MathMul(Task):
    name = "math.mul"
    domain = "math"

    def make(self, rng, split):
        return {"a": rng.randint(1, 12), "b": rng.randint(1, 12),
                "tmpl": rng.randrange(len(MUL_TEMPLATES))}

    def dedupe_key(self, inst):
        # a small table (144 combos): allow each combo once per template so the
        # frozen test split can still reach its quota with unique text
        return "mul:%d:%d:%d" % (inst["a"], inst["b"], inst["tmpl"])

    def bucket_key(self, inst):
        # numeric partition is by operands only, so train/val/test do not share
        # the same multiplication fact
        return "mul:%d:%d" % (inst["a"], inst["b"])

    def render(self, inst):
        a, b = inst["a"], inst["b"]
        prompt, target = MUL_TEMPLATES[inst["tmpl"]]
        return prompt.format(a=a, b=b), target.format(v=a * b)

    def meta(self, inst):
        return {"expr": "%d * %d" % (inst["a"], inst["b"]), "answer": str(inst["a"] * inst["b"])}


CMP_TEMPLATES = [
    ("Fill >, < or = in the blank: {a} ? {b}\nA:", "{s}"),
    ("Compare {a} and {b}. Use >, < or =:\nA:", "{s}"),
    ("{a}和{b}比,选>,<或=\nA:", "{s}"),
    ("计算比较: {a} 与 {b} 的大小,选>,<或=\nA:", "{s}"),
]


@register
class MathCmp(Task):
    name = "math.cmp"
    domain = "math"

    def make(self, rng, split):
        a = rng.randrange(1000)
        if rng.chance(1, 8):          # keep some equal cases in every split
            b = a
        else:
            b = rng.randrange(1000)
            if b == a:
                b = (b + rng.randint(1, 999)) % 1000
                if b == a:
                    b = (a + 1) % 1000
        return {"a": a, "b": b, "tmpl": rng.randrange(len(CMP_TEMPLATES))}

    def dedupe_key(self, inst):
        return "cmp:%d:%d" % (inst["a"], inst["b"])

    def bucket_key(self, inst):
        return "cmp:%d:%d" % (inst["a"], inst["b"])

    def render(self, inst):
        a, b = inst["a"], inst["b"]
        sym = ">" if a > b else ("<" if a < b else "=")
        prompt, target = CMP_TEMPLATES[inst["tmpl"]]
        return prompt.format(a=a, b=b), target.format(s=sym)

    def meta(self, inst):
        a, b = inst["a"], inst["b"]
        sym = ">" if a > b else ("<" if a < b else "=")
        py_sym = "==" if sym == "=" else sym
        return {"expr": "%d %s %d" % (a, py_sym, b), "answer": sym}


MISSING_TEMPLATES = [
    ("{a} + ? = {c}\nA:", "{m}"),
    ("? + {a} = {c}\nA:", "{m}"),
    ("{a}加?等于{c},缺的数是\nA:", "{m}"),
    ("What number is missing: {a} + ? = {c}?\nA:", "{m}"),
]


@register
class MathMissing(Task):
    name = "math.missing"
    domain = "math"

    def make(self, rng, split):
        a = rng.randint(1, 98)
        m = rng.randint(1, 99)
        return {"a": a, "m": m, "c": a + m,
                "tmpl": rng.randrange(len(MISSING_TEMPLATES))}

    def dedupe_key(self, inst):
        return "missing:%d:%d" % (inst["a"], inst["c"])

    def bucket_key(self, inst):
        return "missing:%d:%d" % (inst["a"], inst["c"])

    def render(self, inst):
        a, m, c = inst["a"], inst["m"], inst["c"]
        if a + m != c:
            raise AssertionError("missing-term instance is inconsistent")
        prompt, target = MISSING_TEMPLATES[inst["tmpl"]]
        return prompt.format(a=a, c=c), target.format(m=m)

    def meta(self, inst):
        return {"expr": "%d + %d = %d" % (inst["a"], inst["m"], inst["c"]),
                "answer": str(inst["m"])}


@register
class MathMixed(Task):
    name = "math.mixed"
    domain = "math"

    def make(self, rng, split):
        form = rng.choice([0, 0, 0, 1, 1, 2])
        if form == 0:                     # a + b - c  (non-negative result)
            a = rng.randint(1, 99)
            b = rng.randint(1, 99)
            c = rng.randint(0, a + b)
            expr = "%d + %d - %d" % (a, b, c)
            tmpl = rng.choice([0, 1, 2])
        elif form == 1:                   # a * b + c
            a = rng.randint(1, 12)
            b = rng.randint(1, 12)
            c = rng.randint(0, 99)
            expr = "%d * %d + %d" % (a, b, c)
            tmpl = rng.choice([0, 1, 3])
        else:                             # a + b * c
            a = rng.randint(1, 99)
            b = rng.randint(1, 9)
            c = rng.randint(1, 9)
            expr = "%d + %d * %d" % (a, b, c)
            tmpl = rng.choice([0, 1, 4])
        return {"expr": expr, "tmpl": tmpl, "form": form,
                "a": a, "b": b, "c": c}

    def dedupe_key(self, inst):
        return "mixed:" + inst["expr"]

    def bucket_key(self, inst):
        return "mixed:" + inst["expr"]

    def render(self, inst):
        expr = inst["expr"]
        v = eval(expr, {"__builtins__": {}}, {})   # our own numeric expression
        a, b, c = inst["a"], inst["b"], inst["c"]
        if inst["tmpl"] == 0:
            prompt = "What is %s?\nA:" % expr
        elif inst["tmpl"] == 1:
            prompt = "%s =\nA:" % expr
        elif inst["tmpl"] == 2:
            prompt = "%d加%d再减%d等于多少?\nA:" % (a, b, c)
        elif inst["tmpl"] == 3:
            prompt = "%d乘%d再加%d等于多少?\nA:" % (a, b, c)
        else:
            prompt = "计算: %s\nA:" % expr
        return prompt, str(v)

    def meta(self, inst):
        v = eval(inst["expr"], {"__builtins__": {}}, {})
        return {"expr": inst["expr"], "answer": str(v)}


# --------------------------------------------------------------------------- #
# CODE
# --------------------------------------------------------------------------- #

COMPLETE_OPS = OP_WORDS


def _exec_source(src):
    ns = {}
    exec(compile(src, "<generated>", "exec"), ns)   # nosec - own generated code
    return ns


@register
class CodeComplete(Task):
    name = "code.complete"
    domain = "code"

    def make(self, rng, split):
        kind = rng.choice(["binop", "const", "branch", "branch", "str"])
        name = rng.choice(FUNC_NAMES[split])
        if kind == "binop":
            op, word = rng.choice(COMPLETE_OPS)
            return {"kind": kind, "name": name, "op": op, "word": word}
        if kind == "const":
            return {"kind": kind, "name": name,
                    "k": rng.randint(2, 9), "c": rng.randint(0, 9)}
        if kind == "branch":
            cmp_sym, cmp_word = rng.choice(CMP_WORDS)
            x = rng.randint(0, 9)
            y = rng.randint(0, 9)
            while y == x:
                y = rng.randint(0, 9)
            return {"kind": kind, "name": name, "cmp": cmp_sym,
                    "cmp_word": cmp_word, "x": x, "y": y}
        return {"kind": kind, "name": name, "suffix": rng.choice(STR_SUFFIXES)}

    def dedupe_key(self, inst):
        return "complete:" + json.dumps(inst, sort_keys=True)

    def bucket_key(self, inst):
        return "complete:" + inst["kind"] + ":" + inst["name"]

    def render(self, inst):
        kind, name = inst["kind"], inst["name"]
        if kind == "binop":
            op, word = inst["op"], inst["word"]
            instr = "写函数 %s,返回 a 与 b%s的结果。" % (name, word)
            target = "return a %s b\n" % op
        elif kind == "const":
            k, c = inst["k"], inst["c"]
            instr = "写函数 %s,返回 a 乘 %d 加 %d 的结果。" % (name, k, c)
            target = "return a * %d + %d\n" % (k, c)
        elif kind == "branch":
            cmp_sym, cmp_word = inst["cmp"], inst["cmp_word"]
            x, y = inst["x"], inst["y"]
            instr = "写函数 %s,若 a %s b 返回 %d,否则返回 %d。" % (
                name, cmp_word, x, y)
            target = "if a %s b:\n        return %d\n    return %d\n" % (
                cmp_sym, x, y)
        else:
            suffix = inst["suffix"]
            instr = "写函数 %s,返回 s 后接 \"%s\" 的结果。" % (name, suffix)
            target = "return s + \"%s\"\n" % suffix
        params = "s" if kind == "str" else "a, b"
        prompt = "# %s\ndef %s(%s):\n    " % (instr, name, params)
        src = prompt + target
        tree = ast.parse(src)                    # code must stay syntactically valid
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise AssertionError("completion does not produce a single function")
        ns = _exec_source(src)
        fn = ns[name]
        if kind == "binop":
            for a, b in ((7, 3), (2, 5)):
                if fn(a, b) != eval("a %s b" % inst["op"], {"a": a, "b": b}, {}):
                    raise AssertionError("binop completion semantics mismatch")
        elif kind == "const":
            if fn(4, 0) != 4 * inst["k"] + inst["c"]:
                raise AssertionError("const completion semantics mismatch")
        elif kind == "branch":
            x, y = inst["x"], inst["y"]
            for a, b in ((5, 2), (2, 5), (3, 3)):
                cond = eval("%d %s %d" % (a, inst["cmp"], b), {}, {})
                if fn(a, b) != (x if cond else y):
                    raise AssertionError("branch completion semantics mismatch")
        else:
            if fn("ab") != "ab" + inst["suffix"]:
                raise AssertionError("str completion semantics mismatch")
        return prompt, target

    def meta(self, inst):
        prompt, target = self.render(inst)
        return {"kind": "complete", "prompt_src": prompt, "func_src": prompt + target}


@register
class CodeEval(Task):
    name = "code.eval"
    domain = "code"

    def make(self, rng, split):
        kind = rng.choice(["arith", "arith", "arith", "branch", "branch", "str", "bool"])
        name = rng.choice(FUNC_NAMES[split])
        if kind == "arith":
            op = rng.choice(["+", "-", "*", "//", "%"])
            return {"kind": kind, "name": name, "op": op,
                    "a": rng.randint(1, 9), "b": rng.randint(1, 9)}
        if kind == "branch":
            cmp_sym = rng.choice([">", "<", ">=", "==", "!="])
            x = rng.randint(0, 9)
            y = rng.randint(0, 9)
            while y == x:
                y = rng.randint(0, 9)
            return {"kind": kind, "name": name, "cmp": cmp_sym,
                    "a": rng.randint(0, 9), "b": rng.randint(0, 9),
                    "x": x, "y": y}
        if kind == "str":
            return {"kind": kind, "name": name,
                    "arg": rng.choice(["ann", "bob", "cy", "kim", "li", "mo"]),
                    "suffix": rng.choice(STR_SUFFIXES)}
        return {"kind": kind, "name": name, "cmp": rng.choice([">", "<", "=="]),
                "k": rng.randint(1, 9), "a": rng.randint(0, 9)}

    def dedupe_key(self, inst):
        return "eval:" + json.dumps(inst, sort_keys=True)

    def bucket_key(self, inst):
        return "eval:" + inst["kind"] + ":" + inst["name"]

    def render(self, inst):
        kind, name = inst["kind"], inst["name"]
        if kind == "arith":
            op, a, b = inst["op"], inst["a"], inst["b"]
            func_src = "def %s(a, b):\n    return a %s b\n" % (name, op)
            call = "%s(%d, %d)" % (name, a, b)
            result = eval("a %s b" % op, {"a": a, "b": b}, {})  # nosec
        elif kind == "branch":
            cmp_sym, a, b = inst["cmp"], inst["a"], inst["b"]
            x, y = inst["x"], inst["y"]
            func_src = ("def %s(a, b):\n    if a %s b:\n        return %d\n"
                        "    return %d\n" % (name, cmp_sym, x, y))
            call = "%s(%d, %d)" % (name, a, b)
            result = x if eval("%d %s %d" % (a, cmp_sym, b), {}, {}) else y  # nosec
        elif kind == "str":
            arg, suffix = inst["arg"], inst["suffix"]
            func_src = "def %s(s):\n    return s + \"%s\"\n" % (name, suffix)
            call = "%s(\"%s\")" % (name, arg)
            result = arg + suffix
        else:
            cmp_sym, k, a = inst["cmp"], inst["k"], inst["a"]
            func_src = "def %s(a):\n    return a %s %d\n" % (name, cmp_sym, k)
            call = "%s(%d)" % (name, a)
            result = a > k if cmp_sym == ">" else (a < k if cmp_sym == "<" else a == k)
        ast.parse(func_src)
        ns = _exec_source(func_src)
        fn = ns[name]
        if kind == "str":
            check = fn(inst["arg"])
        else:
            check = fn(inst["a"], inst["b"]) if kind in ("arith", "branch") else fn(inst["a"])
        target = str(result)
        if str(check) != target:
            raise AssertionError("eval answer mismatch")
        prompt = func_src + "\nQ: %s 的输出是\nA:" % call
        return prompt, target

    def meta(self, inst):
        prompt, target = self.render(inst)
        func_src = prompt.split("\n\nQ: ")[0] + "\n"
        call = prompt.split("Q: ")[1].split(" 的输出是")[0]
        return {"kind": "eval", "prompt_src": func_src, "func_src": func_src,
                "call": call, "answer": target}


# --------------------------------------------------------------------------- #
# CHINESE (only the 682 whitelisted Han characters; ASCII digits/punctuation)
# --------------------------------------------------------------------------- #

READING_QTYPES = ["total", "diff", "more", "place", "time", "true", "false"]


@register
class ZhReading(Task):
    name = "zh.reading"
    domain = "zh"

    def make(self, rng, split):
        qtype = rng.choice(READING_QTYPES)
        names = rng.distinct(NAMES_CN[split], 2)
        n1 = rng.randint(1, 9)
        n2 = rng.randint(1, 9)
        if qtype in ("diff", "more", "false"):
            while n1 == n2:
                n2 = rng.randint(1, 9)
        if qtype == "diff" and n2 < n1:
            n1, n2 = n2, n1
        places = rng.distinct(PLACES[split], 2)
        times = rng.distinct(TIMES[split], 2)
        return {
            "qtype": qtype, "n1": n1, "n2": n2,
            "name1": names[0], "name2": names[1],
            "obj": rng.choice(OBJECTS[split]),
            "place": places[0], "place2": places[1],
            "time": times[0], "time2": times[1],
        }

    def dedupe_key(self, inst):
        return "reading:" + json.dumps(inst, sort_keys=True, ensure_ascii=False)

    def _parts(self, inst):
        """Return (prompt, answer, evidence) -- pure, asserts the answer."""
        q = inst["qtype"]
        n1, n2 = inst["n1"], inst["n2"]
        name1, name2 = inst["name1"], inst["name2"]
        obj, place, place2 = inst["obj"], inst["place"], inst["place2"]
        time, time2 = inst["time"], inst["time2"]
        facts = "%s有%d%s%s,%s有%d%s%s。" % (name1, n1, measure(obj), obj, name2, n2, measure(obj), obj)
        if q == "total":
            prompt = ("%s两人一共有多少%s%s?\nA:" % (facts, measure(obj), obj))
            return prompt, str(n1 + n2), facts
        if q == "diff":
            if n2 <= n1:
                raise AssertionError("diff needs n2 > n1")
            prompt = "%s%s比%s多几%s%s?\nA:" % (facts, name2, name1, measure(obj), obj)
            return prompt, str(n2 - n1), facts
        if q == "more":
            if n1 == n2:
                raise AssertionError("more needs n1 != n2")
            winner = name1 if n1 > n2 else name2
            prompt = "%s两人中%s多的是\nA:" % (facts, obj)
            return prompt, winner, facts
        if q == "place":
            evidence = "%s%s在%s。" % (name1, time, place)
            prompt = "读: %s%s在%s还是%s?\nA:" % (evidence, name1, place, place2)
            return prompt, place, evidence
        if q == "time":
            evidence = "%s%s在%s。" % (name1, time, place)
            prompt = "读: %s%s是%s在%s还是%s在%s?\nA:" % (
                evidence, name1, time, place, time2, place)
            return prompt, time, evidence
        evidence = "%s在%s,%s有%d%s%s。" % (name1, place, name1, n1, measure(obj), obj)
        if q == "true":
            prompt = "读: %s%s有%d%s%s,对还是错?\nA:" % (evidence, name1, n1, measure(obj), obj)
            return prompt, "对", evidence
        if n2 == n1:
            raise AssertionError("false needs n2 != n1")
        prompt = "读: %s%s有%d%s%s,对还是错?\nA:" % (evidence, name1, n2, measure(obj), obj)
        return prompt, "错", evidence

    def render(self, inst):
        prompt, answer, _evidence = self._parts(inst)
        return prompt, answer

    def meta(self, inst):
        _prompt, _answer, evidence = self._parts(inst)
        return {"evidence": evidence}


@register
class ZhSynonym(Task):
    name = "zh.synonym"
    domain = "zh"

    def make(self, rng, split):
        pairs = SYN_BY_SPLIT[split]
        idx = rng.randrange(len(pairs))
        a, b = pairs[idx]
        if rng.chance(50):
            a, b = b, a
        others = [p for i, p in enumerate(pairs) if i != idx]
        c = rng.choice(others)[rng.randrange(2)] if others else a
        return {"a": a, "b": b, "c": c, "tmpl": rng.randrange(5),
                "name": rng.choice(NAMES_CN[split])}

    def dedupe_key(self, inst):
        return "syn:" + json.dumps(inst, sort_keys=True, ensure_ascii=False)

    def render(self, inst):
        a, b, c, name, tmpl = inst["a"], inst["b"], inst["c"], inst["name"], inst["tmpl"]
        if tmpl == 0:
            prompt = "读: %s说,'%s'和'%s'意思相同。这句对还是错?\nA:" % (name, a, b)
            return prompt, "对"
        if tmpl == 1:
            prompt = "%s说:'%s'和'%s'意思相同。%s说对还是错?\nA:" % (name, a, b, name)
            return prompt, "对"
        if tmpl == 2:
            prompt = "%s问: 与'%s'意思相同的是'%s'还是'%s'?\nA:" % (name, a, b, c)
            return prompt, b
        if tmpl == 3:
            prompt = "%s说'%s'就是'%s'的意思。这句对还是错?\nA:" % (name, a, b)
            return prompt, "对"
        prompt = "读: %s说,'%s'和'%s'意思相同。这句对还是错?\nA:" % (name, a, c)
        return prompt, "错"

    def meta(self, inst):
        return {"evidence": "%s=%s" % (inst["a"], inst["b"])}


@register
class ZhAntonym(Task):
    name = "zh.antonym"
    domain = "zh"

    def make(self, rng, split):
        pairs = ANT_BY_SPLIT[split]
        idx = rng.randrange(len(pairs))
        a, b = pairs[idx]
        if rng.chance(50):
            a, b = b, a
        others = [p for i, p in enumerate(pairs) if i != idx]
        c_pair = rng.choice(others) if others else (a, b)
        c = c_pair[0]
        d = c_pair[1]
        return {"a": a, "b": b, "c": c, "d": d, "tmpl": rng.randrange(4),
                "name": rng.choice(NAMES_CN[split])}

    def dedupe_key(self, inst):
        return "ant:" + json.dumps(inst, sort_keys=True, ensure_ascii=False)

    def render(self, inst):
        a, b, c, d = inst["a"], inst["b"], inst["c"], inst["d"]
        name, tmpl = inst["name"], inst["tmpl"]
        if tmpl == 0:
            prompt = "读: %s说,'%s'和'%s'意思相同。这句对还是错?\nA:" % (name, a, b)
            return prompt, "错"
        if tmpl == 1:
            prompt = "%s说'%s'对应'%s'。'%s'对应\nA:" % (name, a, b, c)
            return prompt, d
        if tmpl == 2:
            prompt = "%s问: 与'%s'对应的是'%s'还是'%s'?\nA:" % (name, a, b, c)
            return prompt, b
        prompt = "%s说'%s'和'%s'意思相同,%s说对还是错?\nA:" % (name, a, b, name)
        return prompt, "错"

    def meta(self, inst):
        return {"evidence": "对应: %s-%s" % (inst["a"], inst["b"])}


SENTTYPE_STATEMENTS = ["S1", "S2", "S3", "S4"]
SENTTYPE_QUESTIONS = ["Q1", "Q2", "Q3", "Q4"]


@register
class ZhSentType(Task):
    name = "zh.senttype"
    domain = "zh"

    def make(self, rng, split):
        is_question = rng.chance(50)
        kind = rng.choice(SENTTYPE_QUESTIONS if is_question else SENTTYPE_STATEMENTS)
        name = rng.choice(NAMES_CN[split])
        objects = rng.distinct(OBJECTS[split], 2)
        places = rng.distinct(PLACES[split], 2)
        times = rng.distinct(TIMES[split], 2)
        n = rng.randint(1, 9)
        m = rng.randint(1, 9)
        return {"kind": kind, "name": name, "obj": objects[0], "obj2": objects[1],
                "place": places[0], "place2": places[1],
                "time": times[0], "time2": times[1],
                "n": n, "m": m, "prompt_tmpl": rng.randrange(2)}

    def dedupe_key(self, inst):
        return "senttype:" + json.dumps(inst, sort_keys=True, ensure_ascii=False)

    def render(self, inst):
        kind, name = inst["kind"], inst["name"]
        obj, obj2 = inst["obj"], inst["obj2"]
        place, place2 = inst["place"], inst["place2"]
        time = inst["time"]
        n, m = inst["n"], inst["m"]
        if kind == "S1":
            sent = "%s有%d%s%s。" % (name, n, measure(obj), obj)
            answer = "说"
        elif kind == "S2":
            sent = "%s在%s。" % (name, place)
            answer = "说"
        elif kind == "S3":
            sent = "%s%s在%s。" % (name, time, place)
            answer = "说"
        elif kind == "S4":
            sent = "%s有%d%s%s和%d%s%s。" % (name, n, measure(obj), obj, m, measure(obj2), obj2)
            answer = "说"
        elif kind == "Q1":
            sent = "%s有几%s%s?" % (name, measure(obj), obj)
            answer = "问"
        elif kind == "Q2":
            sent = "%s在%s还是%s?" % (name, place, place2)
            answer = "问"
        elif kind == "Q3":
            sent = "%s有%d%s%s,对还是错?" % (name, n, measure(obj), obj)
            answer = "问"
        else:
            sent = "%s是在%s还是在%s?" % (name, place, place2)
            answer = "问"
        if inst["prompt_tmpl"] == 0:
            prompt = "读: %s\n这句在问还是在说?\nA:" % sent
        else:
            prompt = "下面这句在问还是在说: %s\nA:" % sent
        return prompt, answer


# --------------------------------------------------------------------------- #
# LOGIC
# --------------------------------------------------------------------------- #

SEQ_TEMPLATES = [
    ("What is the next number: {terms} ?\nA:", "{v}"),
    ("Continue the sequence: {terms}, __\nA:", "{v}"),
    ("数列 {terms}, 下一项是\nA:", "{v}"),
    ("看数列: {terms}, ? 下一项是\nA:", "{v}"),
]


@register
class LogicSeq(Task):
    name = "logic.seq"
    domain = "logic"

    def make(self, rng, split):
        kind = rng.choice(["arith", "arith", "arith", "alt", "alt", "geo"])
        if kind == "arith":
            start = rng.randint(1, 25)
            step = rng.randint(2, 9)
            terms = [start + i * step for i in range(5)]
            rule = "arithmetic step %d" % step
        elif kind == "alt":
            start = rng.randint(1, 20)
            s1 = rng.randint(2, 9)
            s2 = rng.randint(1, 6)
            terms = [start]
            for i in range(4):
                terms.append(terms[-1] + (s1 if i % 2 == 0 else -s2))
            if min(terms) <= 0 or max(terms) > 999:
                return None
            rule = "alternating +%d -%d" % (s1, s2)
        else:
            start = rng.randint(1, 6)
            ratio = rng.choice([2, 3])
            terms = [start * (ratio ** i) for i in range(5)]
            rule = "geometric x%d" % ratio
        return {"terms": terms, "rule": rule,
                "tmpl": rng.randrange(len(SEQ_TEMPLATES))}

    def dedupe_key(self, inst):
        return "seq:" + ",".join(str(t) for t in inst["terms"])

    def render(self, inst):
        terms = inst["terms"]
        answer = terms[4]
        shown = ", ".join(str(t) for t in terms[:4])
        prompt, target = SEQ_TEMPLATES[inst["tmpl"]]
        return prompt.format(terms=shown), target.format(v=answer)

    def meta(self, inst):
        terms = inst["terms"]
        return {"rule": inst["rule"],
                "given": ", ".join(str(t) for t in terms[:4]),
                "answer": str(terms[4])}


SYL_CN_TEMPLATES = [
    ("所有{d}都是{e}。{x}是{d}。{x}是{e},对还是错?\nA:", "对"),
    ("所有{d}都是{e}。{x}是{e}。{x}是{d},对还是错?\nA:", "错"),
    ("所有{d}都是{e}。{x}不是{e}。{x}不是{d},对还是错?\nA:", "对"),
    ("所有{d}都是{e}。{x}不是{d}。{x}不是{e},对还是错?\nA:", "错"),
]
SYL_EN_TEMPLATES = [
    ("All {dp} are {ep}. {x} is {ad} {ds}. So {x} is {ae} {es}. True or False?\nA:", "True"),
    ("All {dp} are {ep}. {x} is {ae} {es}. So {x} is {ad} {ds}. True or False?\nA:", "False"),
    ("All {dp} are {ep}. {x} is not {ae} {es}. So {x} is not {ad} {ds}. True or False?\nA:", "True"),
    ("All {dp} are {ep}. {x} is not {ad} {ds}. So {x} is not {ae} {es}. True or False?\nA:", "False"),
]


def _en_article(word):
    return "an" if word[0] in "aeiou" else "a"


@register
class LogicSyllogism(Task):
    name = "logic.syllogism"
    domain = "logic"

    def make(self, rng, split):
        lang = rng.choice(["cn", "cn", "en"])
        tmpl = rng.randrange(4)
        if lang == "cn":
            d, e = rng.choice(CN_SYL_PAIRS)
            x = rng.choice(NAMES_CN[split])
            return {"lang": lang, "tmpl": tmpl, "d": d, "e": e, "x": x}
        dp, ds, ep, es = rng.choice(EN_SYL_PAIRS)
        return {"lang": lang, "tmpl": tmpl, "dp": dp, "ds": ds,
                "ep": ep, "es": es, "x": rng.choice(NAMES_EN[split])}

    def dedupe_key(self, inst):
        return "syl:" + json.dumps(inst, sort_keys=True)

    def render(self, inst):
        if inst["lang"] == "cn":
            prompt, answer = SYL_CN_TEMPLATES[inst["tmpl"]]
            return prompt.format(d=inst["d"], e=inst["e"], x=inst["x"]), answer
        prompt, answer = SYL_EN_TEMPLATES[inst["tmpl"]]
        return prompt.format(
            dp=inst["dp"], ep=inst["ep"], x=inst["x"],
            ds=inst["ds"], es=inst["es"],
            ad=_en_article(inst["ds"]), ae=_en_article(inst["es"])), answer

    def meta(self, inst):
        prompt, answer = self.render(inst)
        return {"rule": "syllogism", "given": prompt, "answer": answer}


TRANS_CN_FORMS = [
    ("{a}比{b}{r},{b}比{c}{r}。{a}比{c}{r},对还是错?\nA:", "对"),
    ("{a}比{b}{r},{b}比{c}{r}。{c}比{a}{r},对还是错?\nA:", "错"),
    ("{a}比{b}{r},{b}比{c}{r},{c}比{d}{r}。{a}比{d}{r},对还是错?\nA:", "对"),
    ("{a}比{b}{r},{b}比{c}{r},{c}比{d}{r}。{d}比{a}{r},对还是错?\nA:", "错"),
]
TRANS_EN_FORMS = [
    ("{a} is {r} than {b}. {b} is {r} than {c}. So {a} is {r} than {c}. True or False?\nA:", "True"),
    ("{a} is {r} than {b}. {b} is {r} than {c}. So {c} is {r} than {a}. True or False?\nA:", "False"),
    ("{a} is {r} than {b}. {b} is {r} than {c}. {c} is {r} than {d}. So {a} is {r} than {d}. True or False?\nA:", "True"),
    ("{a} is {r} than {b}. {b} is {r} than {c}. {c} is {r} than {d}. So {d} is {r} than {a}. True or False?\nA:", "False"),
]


@register
class LogicTransitive(Task):
    name = "logic.transitive"
    domain = "logic"

    def make(self, rng, split):
        lang = rng.choice(["cn", "cn", "en"])
        tmpl = rng.randrange(4)
        chain = 4 if tmpl >= 2 else 3
        if lang == "cn":
            names = rng.sample(NAMES_CN[split], chain)
            return {"lang": lang, "tmpl": tmpl,
                    "names": names, "rel": rng.choice(CN_REL)}
        names = rng.sample(NAMES_EN[split], chain)
        return {"lang": lang, "tmpl": tmpl,
                "names": names, "rel": rng.choice(EN_REL)[0]}

    def dedupe_key(self, inst):
        return "trans:" + json.dumps(inst, sort_keys=True)

    def render(self, inst):
        names = inst["names"]
        r = inst["rel"]
        if inst["lang"] == "cn":
            prompt, answer = TRANS_CN_FORMS[inst["tmpl"]]
            return prompt.format(a=names[0], b=names[1], c=names[2],
                                 d=names[3] if len(names) > 3 else names[2],
                                 r=r), answer
        prompt, answer = TRANS_EN_FORMS[inst["tmpl"]]
        return prompt.format(a=names[0], b=names[1], c=names[2],
                             d=names[3] if len(names) > 3 else names[2],
                             r=r), answer

    def meta(self, inst):
        prompt, answer = self.render(inst)
        return {"rule": "transitivity", "given": prompt, "answer": answer}


@register
class LogicRank(Task):
    name = "logic.rank"
    domain = "logic"

    def make(self, rng, split):
        name = rng.choice(["cn", "cn", "en"])
        order = rng.sample(NAMES_CN[split] if name == "cn" else NAMES_EN[split], 3)
        style = rng.choice(["ahead", "behind", "position"])
        qkind = rng.randrange(2)
        prompt_tmpl = rng.randrange(2)
        return {"lang": name, "order": order, "style": style,
                "qkind": qkind, "prompt_tmpl": prompt_tmpl}

    def dedupe_key(self, inst):
        return "rank:" + json.dumps(inst, sort_keys=True)

    def render(self, inst):
        order = inst["order"]
        a, b, c = order
        style = inst["style"]
        qkind = inst["qkind"]
        answer = None
        if inst["lang"] == "cn":
            if style == "ahead":
                clue = "%s在%s前面,%s在%s前面。" % (a, b, b, c)
                answer = a if qkind == 0 else c
                q = "最前面的是" if qkind == 0 else "最后面的是"
                head = "3人排位。"
            elif style == "behind":
                clue = "%s在%s后面,%s在%s后面。" % (a, b, b, c)
                answer = c if qkind == 0 else a
                q = "最前面的是" if qkind == 0 else "最后面的是"
                head = "3人排位。"
            else:
                clue = "%s在2位,%s在%s前面,%s在%s后面。" % (b, a, b, c, b)
                answer = a if qkind == 0 else c
                q = "1位的是" if qkind == 0 else "3位的是"
                head = "3人排位。"
            if inst["prompt_tmpl"] == 0:
                prompt = "%s%s%s\nA:" % (head, clue, q)
            else:
                prompt = "读: %s%s问: %s\nA:" % (head, clue, q)
            return prompt, answer
        if style == "ahead":
            clue = "%s is ahead of %s. %s is ahead of %s." % (a, b, b, c)
            answer = a if qkind == 0 else c
            q = "Who is first?" if qkind == 0 else "Who is last?"
        elif style == "behind":
            clue = "%s is behind %s. %s is behind %s." % (a, b, b, c)
            answer = c if qkind == 0 else a
            q = "Who is first?" if qkind == 0 else "Who is last?"
        else:
            clue = ("%s is in position 2. %s is ahead of %s. %s is behind %s."
                    % (b, a, b, c, b))
            answer = a if qkind == 0 else c
            q = "Who is in position 1?" if qkind == 0 else "Who is in position 3?"
        if inst["prompt_tmpl"] == 0:
            prompt = "Three people line up. %s %s\nA:" % (clue, q)
        else:
            prompt = "Three people line up. %s Q: %s\nA:" % (clue, q)
        return prompt, answer

    def meta(self, inst):
        prompt, answer = self.render(inst)
        return {"rule": "ordering", "given": prompt, "answer": answer}


# --------------------------------------------------------------------------- #
# Build / serialise / manifest
# --------------------------------------------------------------------------- #

def _assign_ids_and_sort():
    for split in SPLIT_ORDER:
        store = STORES[split]
        store.samples.sort(key=lambda s: (DOMAIN_ORDER.index(s["domain"]),
                                          TASK_ORDER.index(s["task"]),
                                          s["_seq"]))
        counters = {}
        for sample in store.samples:
            task = sample["task"]
            idx = counters.get(task, 0)
            counters[task] = idx + 1
            slug = task.replace(".", "-")
            sample["id"] = "%s-%s-%05d" % (split, slug, idx)
            del sample["_seq"]


def _jsonl_bytes(samples):
    lines = [json.dumps(s, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":")) for s in samples]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _token_stats(samples, tok):
    counts = []
    for s in samples:
        counts.append(tok.n_tokens(s["prompt"]) + tok.n_tokens(s["target"]) + 2)
    counts.sort()
    n = len(counts)
    return {
        "min": counts[0], "max": counts[-1],
        "mean": round(sum(counts) / n, 3),
        "p50": counts[n // 2], "p95": counts[int(n * 0.95)],
    }


def _domain_task_counts(samples):
    by_domain = {}
    by_task = {}
    for s in samples:
        by_domain[s["domain"]] = by_domain.get(s["domain"], 0) + 1
        by_task[s["task"]] = by_task.get(s["task"], 0) + 1
    return (dict(sorted(by_domain.items())), dict(sorted(by_task.items())))


def build_records(tok):
    set_whitelist(tok.chars)
    generate_all(tok)
    _assign_ids_and_sort()
    records = {}
    for split in SPLIT_ORDER:
        samples = [dict(s) for s in STORES[split].samples]
        records[split] = samples
    return records


def _leakage_report(records):
    def text_set(samples):
        return {s["prompt"] + "\x00" + s["target"] for s in samples}

    tr, va, te = (records["train"], records["val"], records["test"])
    tr_t, va_t, te_t = text_set(tr), text_set(va), text_set(te)
    return {
        "text_overlap_train_test": len(tr_t & te_t),
        "text_overlap_val_test": len(va_t & te_t),
        "text_overlap_train_val": len(tr_t & va_t),
        "id_overlap_train_test": len({s["id"] for s in tr} & {s["id"] for s in te}),
        "duplicate_texts_train": len(tr) - len(tr_t),
        "duplicate_texts_val": len(va) - len(va_t),
        "duplicate_texts_test": len(te) - len(te_t),
    }


def _readme_text(manifest):
    c = manifest["counts"]
    lines = [
        "# teacher/deepseek 课程数据（全部合成，无第三方文本）",
        "",
        "本目录由 `src/gen_curriculum.py` 确定性生成，纯标准库、无联网、无可变输入。",
        "所有题目由本仓库自撰模板 + 程序化参数实例化生成；答案在生成时由程序计算并断言，",
        "不引用任何第三方数据集的文本，因此没有版权/许可问题。",
        "",
        "## 文件",
        "",
        "| 文件 | 条数 | sha256 |",
        "| --- | --- | --- |",
    ]
    for split in SPLIT_ORDER:
        info = manifest["splits"][split]
        lines.append("| `%s` | %d | `%s` |" % (info["file"], info["count"], info["sha256"]))
    lines += [
        "| `manifest.json` | - | 每文件哈希、条数、token 统计、生成配置 |",
        "",
        "## 格式",
        "",
        "每条一行 JSON：`{\"id\",\"domain\",\"task\",\"prompt\",\"target\",\"meta\"}`。",
        "训练拼接：`BOS + encode(prompt) + encode(target) + EOS`，只对 target/EOS 计 loss。",
        "token 上限：`len(encode(prompt)) + len(encode(target)) + 2 <= 170`（context 192）。",
        "",
        "* math / zh / logic / code.eval：prompt 以 `\\nA:` 结尾，target 只含答案正文。",
        "* code.complete：prompt 是原始代码前缀（以缩进结尾），target 是补全行（以 `\\n` 结尾）；",
        "  `meta.prompt_src` + `meta.func_src` 供 AST 校验（`ast.parse(prompt+target)`）。",
        "",
        "## 四域任务分布",
        "",
        "| domain | task | train | val | test |",
        "| --- | --- | --- | --- | --- |",
    ]
    for task in TASK_ORDER:
        row = manifest["tasks"][task]
        lines.append("| %s | `%s` | %d | %d | %d |" % (
            task.split(".")[0], task, row["train"], row["val"], row["test"]))
    lines += [
        "",
        "| split | 合计 |",
        "| --- | --- |",
    ]
    for split in SPLIT_ORDER:
        lines.append("| %s | %d |" % (split, c[split]))
    lines += [
        "",
        "## 数据源与答案正确性",
        "",
        "* math：`a+b`、`a-b`、`a*b`（1..12 乘法表）、比较（`>`/`<`/`=`）、",
        "  缺项 `a+?=c`、两步混合；答案用 Python 表达式/等式程序校验，`meta.expr` 可复算。",
        "* code：`complete` 为目标补全行，`ast.parse(prompt+target)` 必须成功且函数可执行；",
        "  `eval` 给函数源码 + 调用求输出，`meta.call`/`meta.answer` 可执行复核。",
        "* zh：短阅读（数量/地点/时间/是非/比较）、同义/反义、句子类型（问/说）；",
        "  只用 tokenizer 的 682 个 Han 字白名单，答案 <= 6 字，证据句在 `meta.evidence`。",
        "* logic：数列下一项（等差/交替/等比）、三段论是非、传递关系、排位；",
        "  答案由实例数据程序推导（`meta.rule`/`meta.given`/`meta.answer`）。",
        "",
        "## split 隔离与冻结",
        "",
        "生成顺序固定为 `test -> val -> train`：test 先落盘即冻结，train/val 生成时跳过任何",
        "已出现在 test（或对方）的实例 key 与 `prompt+target` 文本。实例池也按 split 划分：",
        "* math 数值实例按实例 key 的 SHA-256 桶划分（test/val/train 桶区间互斥）；",
        "* code / zh / logic 使用 split 私有词表（函数名、人名、物品、地点、时间、同/反义对），",
        "  同一实例不会跨 split 复用；闭集任务（如数列）按 key 去重后先给 test。",
        "",
        "生成时断言：test 文本不在 train、val 文本不在 train，文件内无重复文本/ID。",
        "`tests/test_no_leakage.py` 会从磁盘重新检查全部约束，并核对 test 文件哈希未被改动。",
        "test 集自首次生成后即冻结，不得用于调参；val 仅用于选 checkpoint。",
        "",
        "## 泄漏检查结果（生成时）",
        "",
        "```json",
        json.dumps(manifest["leakage"], indent=2, ensure_ascii=False),
        "```",
        "",
        "## token 统计",
        "",
        "| split | min | p50 | mean | p95 | max |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for split in SPLIT_ORDER:
        t = manifest["splits"][split]["tokens"]
        lines.append("| %s | %d | %d | %s | %d | %d |" % (
            split, t["min"], t["p50"], t["mean"], t["p95"], t["max"]))
    lines += [
        "",
        "## 已知取舍（682 字白名单限制）",
        "",
        "tokenizer 只认 682 个 Han 字，其余汉字每个退化为 3 个 byte token，故本数据集：",
        "* 数字一律用 ASCII（中文数词 三/四/五/六/七/八/九/百/千/万 不在白名单）；",
        "* 疑问句式避开 吗/呢/谁/哪/什么/怎么，改用 `对还是错?`、`A还是B?`、`几个?`、`是否`；",
        "* 部分常用词不可用（花、苹果、学校、医院、商店、中午、高、快、黑、红、蓝、黄、假 等），",
        "  阅读/逻辑题改用白名单内可写通顺的词（球/书/笔/杯/伞/猫/狗/鸟/山/湖/海/桥/院子/公园…）；",
        "* 中文答案限定 1..6 个白名单字（如 对/错/问/说/人名/单字反义），不做长句生成。",
        "若后续需要更丰富的中文，需扩展 tokenizer 的 Han 字符表后重新生成（会改变哈希）。",
        "",
        "## 复现",
        "",
        "```bash",
        "python3 src/gen_curriculum.py          # 重新生成 data/（字节级可复现）",
        "python3 src/gen_curriculum.py --check  # 校验磁盘数据与生成器输出一致",
        "python3 -m unittest discover -s tests  # 泄漏/格式/token/AST 校验",
        "```",
        "",
        "生成配置：",
        "",
        "```json",
        json.dumps({
            "seeds": manifest["seeds"],
            "max_tokens": manifest["max_tokens"],
            "bucket_plans": manifest["config"]["bucket_plans"],
            "split_generation_order": manifest["config"]["split_generation_order"],
        }, indent=2, ensure_ascii=False),
        "```",
        "",
    ]
    return "\n".join(lines)


def build_manifest(records, tok, files):
    counts = {split: len(records[split]) for split in SPLIT_ORDER}
    tasks = {}
    for task in TASK_ORDER:
        tasks[task] = {
            split: sum(1 for s in records[split] if s["task"] == task)
            for split in SPLIT_ORDER
        }
    splits = {}
    for split in SPLIT_ORDER:
        by_domain, by_task = _domain_task_counts(records[split])
        splits[split] = {
            "file": "%s.jsonl" % split,
            "sha256": files[split]["sha256"],
            "bytes": files[split]["bytes"],
            "count": counts[split],
            "domains": by_domain,
            "tasks": by_task,
            "tokens": _token_stats(records[split], tok),
        }
    tok_path = getattr(tok, "path", DEFAULT_TOKENIZER)
    return {
        "format": "summeretto-teacher-deepseek-curriculum-v1",
        "generator": "src/gen_curriculum.py",
        "generator_sha256": sha256_file(PROJECT / "src" / "gen_curriculum.py"),
        "created_for": "summeretto-mini teacher/deepseek (1,235,456-param, 6-layer, context 192)",
        "tokenizer": {
            "path": str(tok_path),
            "sha256": sha256_file(tok_path),
            "vocab": tok.vocab,
            "context": tok.meta.get("context", 192),
            "layers": tok.meta.get("layers", 6),
            "han_whitelist": len(tok.chars),
        },
        "max_tokens": MAX_TOKENS,
        "special_tokens": {"pad": 0, "bos": BOS_ID, "eos": EOS_ID},
        "counts": counts,
        "tasks": tasks,
        "splits": splits,
        "seeds": {split: SEEDS[split] for split in SPLIT_ORDER},
        "config": {
            "split_generation_order": list(SPLIT_ORDER),
            "test_frozen": True,
            "bucket_plans": {k: list(v) for k, v in BUCKET_PLANS.items()},
            "dedupe": "instance_key + prompt+target text across splits",
        },
        "leakage": _leakage_report(records),
        "notes": [
            "All samples are synthetic (self-written templates, programmatically "
            "instantiated); no third-party corpus text is used.",
            "test was generated first and is frozen; train/val never reuse a test "
            "instance or rendered text.",
            "Chinese text uses only the tokenizer's 682-char Han whitelist; ASCII "
            "digits/punctuation are unrestricted.",
            "val is for checkpoint selection only; test must not be used for tuning.",
        ],
    }


def write_all(records, tok, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blobs = {}
    files = {}
    for split in SPLIT_ORDER:
        blob = _jsonl_bytes(records[split])
        blobs[split] = blob
        files[split] = {"sha256": sha256_bytes(blob), "bytes": len(blob)}
    manifest = build_manifest(records, tok, files)
    readme = _readme_text(manifest)
    manifest_blob = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
                     + "\n").encode("utf-8")
    for split in SPLIT_ORDER:
        (out_dir / ("%s.jsonl" % split)).write_bytes(blobs[split])
    (out_dir / "manifest.json").write_bytes(manifest_blob)
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return manifest, blobs


def check_all(records, out_dir):
    out_dir = Path(out_dir)
    problems = []
    for split in SPLIT_ORDER:
        blob = _jsonl_bytes(records[split])
        path = out_dir / ("%s.jsonl" % split)
        if not path.exists():
            problems.append("missing %s" % path)
            continue
        on_disk = path.read_bytes()
        if on_disk != blob:
            problems.append("%s differs from generator output (sha=%s, disk=%s)"
                            % (path.name, sha256_bytes(blob), sha256_bytes(on_disk)))
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DATA_DIR), help="output directory (default: data/)")
    parser.add_argument("--check", action="store_true",
                        help="verify that files on disk are reproducible from the generator")
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    args = parser.parse_args(argv)

    tok = load_tokenizer(args.tokenizer)
    records = build_records(tok)
    if args.check:
        problems = check_all(records, args.out)
        if problems:
            for p in problems:
                print("MISMATCH:", p)
            return 1
        print("OK: %s reproduces exactly (%d samples)"
              % (args.out, sum(len(v) for v in records.values())))
        return 0
    manifest, _ = write_all(records, tok, args.out)
    print("wrote %s: %s" % (args.out, ", ".join(
        "%s=%d" % (split, manifest["counts"][split]) for split in SPLIT_ORDER)))
    print("test sha256:", manifest["splits"]["test"]["sha256"])
    print("leakage:", json.dumps(manifest["leakage"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
