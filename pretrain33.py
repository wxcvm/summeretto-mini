"""Continued pretraining on local CPython sources, with module-level holdout."""
import argparse, ast, hashlib, json, random, sys, sysconfig
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from model import UnicodeHybrid
from moe12 import MiniMoE
from pretrain10 import corpus
from train12 import pack
from train24 import tasks
from train31 import diagnostic

TRAIN = ('bisect', 'heapq', 'textwrap', 'functools', 'statistics', 'copy')
TEST = ('fractions', 'calendar', 'difflib')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source_data(root, names, t, n):
    result = {'code': [], 'docs': []}
    for name in names:
        text = (root / (name+'.py')).read_text(encoding='utf-8')
        docs = [ast.get_docstring(node) for node in ast.walk(ast.parse(text))
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
        for key, strings in [('code', [text]), ('docs', [s for s in docs if s])]:
            for s in strings:
                ids = t.encode(s, bos=True, eos=True)
                for i in range(0, len(ids)-n, n):
                    result[key].append(torch.tensor(ids[i:i+n+1]))
    return {k: torch.stack(v) for k,v in result.items()}

@torch.inference_mode()
def assess(m, sets):
    m.eval(); out = {}
    for k, data in sets.items():
        loss = correct = count = 0
        for b in data.split(4):
            z = m(b[:, :-1])[0]; y = b[:, 1:]
            loss += F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum').item()
            correct += int((z.argmax(-1)==y).sum()); count += y.numel()
        out[k] = dict(loss=loss/count, correct=correct, tokens=count)
    return out

def run(checkpoint, out, steps, root):
    torch.set_num_threads(2); torch.manual_seed(3333); rng = random.Random(3333)
    ck = torch.load(checkpoint, weights_only=True, map_location='cpu')
    t = UnicodeHybrid(ck['chars'], ck['merges']); cfg = Config(**ck['config']); n = 96
    m = MiniMoE(cfg, n); m.load_state_dict(ck['state']); m.eval()
    assert set(TRAIN).isdisjoint(TEST)
    train = source_data(root, TRAIN, t, n); test = source_data(root, TEST, t, n)
    gen = torch.Generator().manual_seed(3334)
    held = {k: v[torch.randperm(len(v), generator=gen)[:16]] for k,v in test.items()}
    replay = {k: pack(v,t) for k,v in corpus(1,80).items()}
    old = {k: pack(v,t)[:8] for k,v in corpus(90,100).items()}
    def evaluation():
        return dict(new=assess(m, held), old=assess(m,old), prior=diagnostic(m,t,tasks('test')+tasks('paraphrase')))
    before = evaluation(); print('before',json.dumps(before),flush=True)
    opt = torch.optim.AdamW(m.parameters(),lr=.0003); counts = dict(code=0,docs=0,replay=0)
    for step in range(steps):
        m.train(); b=torch.stack([rng.choice(train[k]) for k in ('code','docs')]); z,aux,_=m(b[:,:-1])
        loss=F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux
        counts['code']+=n; counts['docs']+=n
        r=torch.stack([rng.choice(v) for v in replay.values()]); z,aux,_=m(r[:,:-1])
        loss+=.5*(F.cross_entropy(z.flatten(0,1),r[:,1:].reshape(-1))+.05*aux);counts['replay']+=r[:,1:].numel()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if (step+1)%4==0:print('step',step+1,'loss',float(loss.detach()),flush=True)
    after=evaluation();out.mkdir(parents=True,exist_ok=True);dest=out/'candidate.pt';torch.save(dict(ck,context=n,state=m.state_dict()),dest)
    clone=MiniMoE(cfg,n);clone.load_state_dict(torch.load(dest,weights_only=True)['state']);clone.eval();m.eval()
    with torch.no_grad():torch.testing.assert_close(m(b[:,:-1])[0],clone(b[:,:-1])[0])
    result=dict(scope='local CPython source/docstrings; module-disjoint new holdout; no general language or code execution claim',python=sys.version,license_sha256=sha(root/'LICENSE.txt'),sources={k:sha(root/(k+'.py')) for k in TRAIN+TEST},train_modules=TRAIN,test_modules=TEST,train_windows={k:len(v) for k,v in train.items()},test_windows={k:len(v) for k,v in held.items()},context=n,params=sum(p.numel() for p in m.parameters()),steps=steps,targets=counts,before=before,after=after,base_sha256=sha(checkpoint),candidate_sha256=sha(dest),reload=True)
    (out/'results.json').write_text(json.dumps(result,indent=2));print('after',json.dumps(after),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=24,choices=range(1,301));p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));a=p.parse_args();run(a.checkpoint,a.out,a.steps,a.stdlib)
