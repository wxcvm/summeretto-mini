"""Seeded structured-memory checks with known injected evidence."""
import argparse
import json
import random
from pathlib import Path
from memory20 import Fact, Memory


def run():
    results = []
    for size in (8, 128, 4096):
        for seed in (2001, 2002):
            rng = random.Random(seed)
            counts = {s: dict(n=0, correct=0, last_write_correct=0, evidence_correct=0)
                      for s in ('found', 'missing', 'conflict')}
            for status in counts:
                for i in range(32):
                    key = f'query-{i}'
                    facts = [Fact(f'distractor-{j}', str(rng.randrange(10000)), f'doc-{j}') for j in range(size)]
                    planted = [] if status == 'missing' else [Fact(key, 'A', 'source-1'), Fact(key, 'A', 'source-2')]
                    if status == 'conflict':
                        planted.append(Fact(key, 'B', 'source-3'))
                    facts.extend(planted)
                    rng.shuffle(facts)
                    r = Memory(facts).query(key)
                    expected = 'A' if status == 'found' else None
                    c = counts[status]
                    c['n'] += 1
                    c['correct'] += int((r.status, r.value) == (status, expected))
                    c['evidence_correct'] += int(set(r.evidence) == set(planted))
                    last = {f.key: f.value for f in facts}.get(key)
                    baseline_status = 'missing' if last is None else 'found'
                    c['last_write_correct'] += int((baseline_status, last) == (status, expected))
            results.append(dict(distractors=size, seed=seed, counts=counts))
    return dict(scope='exact structured lookup; not learned recall or semantic retrieval', results=results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(run(), indent=2))
    print(a.out.read_text())
