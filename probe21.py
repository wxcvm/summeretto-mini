"""Compare SQLite temporal memory with an independent interval oracle."""
import argparse
import json
import random
import tempfile
from pathlib import Path
from memory20 import Fact
from memory21 import TemporalMemory


def run():
    total = correct = evidence_correct = revisions = 0
    counts = dict(found=0, missing=0, conflict=0)
    for seed in (2101, 2102, 2103):
        rng = random.Random(seed)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'memory.db'
            mem = TemporalMemory(path)
            histories = {}
            for k in range(32):
                for s in range(3):
                    start = rng.randrange(4)
                    for _ in range(5):
                        f = Fact(str(k), str(rng.randrange(3)), str(s))
                        stop = start + rng.randrange(1, 9) if rng.random() < .7 else None
                        mem.revise(f, start, stop)
                        histories.setdefault((f.key, f.source), []).append((start, stop, f))
                        start += rng.randrange(1, 7)
                        revisions += 1
            mem = TemporalMemory(path)
            for k in range(34):
                for t in range(40):
                    expected = set()
                    for s in range(3):
                        prior = [row for row in histories.get((str(k), str(s)), []) if row[0] <= t]
                        if prior:
                            _, stop, f = prior[-1]
                            if stop is None or t < stop:
                                expected.add(f)
                    values = {f.value for f in expected}
                    status = 'missing' if not values else 'found' if len(values) == 1 else 'conflict'
                    value = next(iter(values)) if status == 'found' else None
                    result = mem.query(str(k), t)
                    total += 1
                    counts[status] += 1
                    correct += (result.status, result.value) == (status, value)
                    evidence_correct += set(result.evidence) == expected
    return dict(scope='synthetic temporal exact-key specification test', seeds=[2101,2102,2103], revisions=revisions, queries=total, correct=correct, evidence_correct=evidence_correct, status_counts=counts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    result = run(); a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2)); print(a.out.read_text())
    assert result['correct'] == result['evidence_correct'] == result['queries']
