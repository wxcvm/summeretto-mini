"""Local, provenance-labelled hybrid inference; no external service calls."""
import argparse
import json
import re
from urllib import request, error
from dataclasses import dataclass, asdict

# Match the entire prompt, never evaluate arbitrary expressions.
_DIRECT = re.compile(r'\s*(?:计算\s*[:：]\s*)?([0-9]{1,9})\s*\+\s*([0-9]{1,9})\s*(?:=\s*)?\s*')
_ZH = re.compile(r'\s*([0-9]{1,9})\s*与\s*([0-9]{1,9})\s*相加等于多少[？?]\s*(?:答案[:：]\s*)?')

@dataclass(frozen=True)
class Answer:
    text: str
    source: str
    model: str | None

class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

class LocalRuntime:
    def __init__(self, model, port=8080, timeout=120, tools=True):
        if not isinstance(model, str) or not model.strip():
            raise ValueError('model ID required')
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError('invalid port')
        self.model, self.port, self.timeout, self.tools = model, port, timeout, tools
        self.opener = request.build_opener(request.ProxyHandler({}), NoRedirect())

    def answer(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 65536:
            raise ValueError('invalid prompt')
        if self.tools:
            match = _DIRECT.fullmatch(prompt) or _ZH.fullmatch(prompt)
            if match:
                return Answer(str(int(match[1]) + int(match[2])), 'exact-addition-tool', None)
        data = json.dumps({'model':self.model,'messages':[{'role':'user','content':prompt}],
                           'temperature':0,'max_tokens':256,'stream':False}).encode('utf-8')
        req = request.Request(f'http://127.0.0.1:{self.port}/v1/chat/completions', data=data,
                              headers={'Content-Type':'application/json'}, method='POST')
        with self.opener.open(req, timeout=self.timeout) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError('response too large')
        result = json.loads(raw)
        text = result['choices'][0]['message']['content']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('empty or invalid completion')
        return Answer(text, 'local-backend', result.get('model') or self.model)

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('prompt');p.add_argument('--model',default='summeretto-qwen');p.add_argument('--port',type=int,default=8080);p.add_argument('--model-only',action='store_true');a=p.parse_args()
    try:
        print(json.dumps(asdict(LocalRuntime(a.model,a.port,tools=not a.model_only).answer(a.prompt)),ensure_ascii=False))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        p.exit(1, f'Inference failed: {e}\n')
