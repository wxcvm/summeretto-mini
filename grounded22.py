"""Temporal recall with an optional LM style selector; facts remain deterministic."""
import json
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from memory20 import Fact


@dataclass(frozen=True)
class Answer:
    status: str
    value: str | None
    evidence: tuple[Fact, ...]
    text: str
    style: int | None


class StyleScorer:
    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model.eval(), tokenizer

    @torch.inference_mode()
    def __call__(self, key, value):
        t, m = self.tokenizer, self.model
        prefix = t.encode('Key: '+key+'\n', bos=True)
        tails = [t.encode(s+json.dumps(value, ensure_ascii=False), eos=True)
                 for s in ('Value: ', 'Recorded: ')]
        if any(len(prefix)+len(tail)-1 > m.context for tail in tails):
            return None
        scores = []
        for tail in tails:
            ids = torch.tensor([prefix+tail], device=m.emb.weight.device)
            logits = m(ids[:, :-1])[0][0, len(prefix)-1:]
            scores.append(float(-F.cross_entropy(logits.float(), ids[0, len(prefix):])))
        return max(range(2), key=scores.__getitem__) if all(torch.isfinite(torch.tensor(scores))) else None


def answer(memory, key, at, scorer=None):
    r = memory.query(key, at)
    if r.status == 'missing':
        return Answer(r.status, None, r.evidence, 'No active record.', None)
    if r.status == 'conflict':
        return Answer(r.status, None, r.evidence, 'Conflicting active records.', None)
    if r.status != 'found' or r.value is None:
        raise ValueError('invalid recall state')
    style = None if scorer is None else scorer(key, r.value)
    if type(style) is not int or style not in (0, 1):
        style = None
    text = ('Recorded: ' if style == 1 else 'Value: ')+json.dumps(r.value, ensure_ascii=False)
    return Answer(r.status, r.value, r.evidence, text, style)
