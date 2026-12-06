"""Strict local backend handshake, bounded session and weight-file verification."""
import argparse
import hashlib
import json
from pathlib import Path
from dataclasses import asdict
from urllib import request
from runtime71 import LocalRuntime, Answer, _DIRECT, _ZH


def verify_gguf(path, expected):
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('expected lowercase SHA256 required')
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        if f.read(4) != b'GGUF':
            raise ValueError('not a GGUF file')
        f.seek(0)
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError('weight hash mismatch')
    return h.hexdigest()


class Session(LocalRuntime):
    def __init__(self, model, port=8080, timeout=120, tools=True, budget=16000):
        super().__init__(model, port, timeout, tools)
        if type(budget) is not int or not 256 <= budget <= 65536:
            raise ValueError('invalid character budget')
        self.budget = budget
        self.history = []

    def _json(self, path, body=None):
        data = None if body is None else json.dumps(body).encode('utf-8')
        req = request.Request(f'http://127.0.0.1:{self.port}{path}', data=data,
                              headers={'Content-Type': 'application/json'})
        with self.opener.open(req, timeout=self.timeout) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError('response too large')
        return json.loads(raw)

    def check_backend(self):
        ids = [m['id'] for m in self._json('/v1/models')['data']]
        if self.model not in ids:
            raise ValueError('configured model not advertised')
        return self.model

    def reset(self):
        self.history.clear()

    def answer(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > self.budget:
            raise ValueError('invalid or oversized prompt')
        pending = self.history + [{'role': 'user', 'content': prompt}]
        if sum(len(m['content']) for m in pending) > self.budget:
            raise ValueError('history budget exceeded; reset session')
        match = (_DIRECT.fullmatch(prompt) or _ZH.fullmatch(prompt)) if self.tools else None
        if match:
            ans = Answer(str(int(match[1]) + int(match[2])), 'exact-addition-tool', None)
        else:
            self.check_backend()
            result = self._json('/v1/chat/completions', {'model': self.model,
                'messages': pending, 'temperature': 0, 'max_tokens': 256, 'stream': False})
            if result.get('model') != self.model:
                raise ValueError('completion model mismatch')
            text = result['choices'][0]['message']['content']
            if not isinstance(text, str) or not text.strip():
                raise ValueError('invalid completion')
            ans = Answer(text, 'local-backend', self.model)
        if sum(len(m['content']) for m in pending) + len(ans.text) > self.budget:
            raise ValueError('answer exceeds session budget; reset session')
        self.history = pending + [{'role': 'assistant', 'content': ans.text}]
        return ans


def benchmark(session):
    """Fixed smoke suite; each prompt independent; not a general benchmark."""
    cases = [(f'计算：{a}+{b}=', str(a+b)) for a,b in [(17,28),(26,74),(59,68),(93,19),(48,37),(12,88),(79,92),(31,46)]]
    rows = []
    for prompt, expected in cases:
        session.reset()
        try:
            ans = session.answer(prompt)
            rows.append(dict(prompt=prompt, expected=expected, **asdict(ans), correct=ans.text.strip()==expected))
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            rows.append(dict(prompt=prompt, expected=expected, source='error', error=str(exc), correct=False))
    return {'cases':rows, 'correct':sum(r['correct'] for r in rows), 'total':len(rows),
            'sources':{s:sum(r['source']==s for r in rows) for s in ('local-backend','exact-addition-tool','error')}}

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='summeretto-qwen');p.add_argument('--port',type=int,default=18071);p.add_argument('--timeout',type=float,default=120);p.add_argument('--gguf',type=Path);p.add_argument('--sha256');p.add_argument('--tools',action='store_true');p.add_argument('--benchmark',action='store_true');a=p.parse_args()
    if bool(a.gguf)!=bool(a.sha256):p.error('--gguf and --sha256 must be supplied together')
    if a.gguf:print('Local GGUF file SHA256:',verify_gguf(a.gguf,a.sha256))
    s=Session(a.model,a.port,a.timeout,tools=a.tools)
    if a.benchmark:
        r=benchmark(s);print(json.dumps(r,ensure_ascii=False,indent=2));raise SystemExit(int(bool(r['sources']['error'])))
    while True:
        try:prompt=input('> ')
        except (EOFError,KeyboardInterrupt):break
        if prompt=='/reset':s.reset();continue
        try:print(json.dumps(asdict(s.answer(prompt)),ensure_ascii=False))
        except (OSError,ValueError,KeyError,IndexError,TypeError) as e:print('Inference failed:',e)
