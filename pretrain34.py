"""Mixed continued pretraining with a restricted expression execution probe."""
import argparse, ast, json, random, sysconfig
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from model import UnicodeHybrid, batch
from moe12 import MiniMoE
from pretrain10 import corpus
from train12 import pack
from train24 import row, tasks
from train31 import diagnostic
from pretrain33 import source_data, assess, sha, TRAIN, TEST

TRAIN34 = TRAIN + ('operator', 'numbers', 'string')
TEST34 = ('random', 'pprint')
TASKS = [('double', lambda x: 2*x), ('square', lambda x: x*x),
         ('increment', lambda x: x+1), ('decrement', lambda x: x-1),
         ('negate', lambda x: -x), ('triple', lambda x: 3*x)]
VALUES = (-7, -1, 0, 2, 9)


def check(text, oracle):
    if len(text)>128: return False,False
    try: tree=ast.parse(text.strip(),mode='eval')
    except (SyntaxError,ValueError): return False,False
    nodes=list(ast.walk(tree))
    if len(nodes)>32: return False,False
    for n in nodes:
        if isinstance(n,ast.Name) and n.id=='x': continue
        if isinstance(n,ast.Constant) and type(n.value) is int and abs(n.value)<=100: continue
        if type(n) in (ast.Expression,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.UAdd,ast.USub,ast.Load): continue
        return False,False
    code=compile(tree,'<restricted-expression>','eval')
    return True,all(eval(code,{'__builtins__':{}},{'x':x})==oracle(x) for x in VALUES)


@torch.inference_mode()
def code_probe(m,t):
    m.eval();records=[]
    for name,oracle in TASKS:
        ids=t.encode(f'def {name}(x):\n    return ',bos=True);out=[]
        for _ in range(24):
            if len(ids)>=m.context: break
            v=int(m(torch.tensor([ids]))[0][0,-1].argmax())
            if v==2: break
            ids.append(v);out.append(v)
            if '\n' in t.decode(out,errors='replace'):break
        text=t.decode(out,errors='replace').split('\n',1)[0]
        valid,correct=check(text,oracle)
        records.append(dict(task=name,generated=text,valid=valid,correct=correct))
    return dict(n=len(records),valid=sum(r['valid'] for r in records),correct=sum(r['correct'] for r in records),records=records)


def run(path,out,steps,root):
    torch.set_num_threads(2);torch.manual_seed(3434);rng=random.Random(3434)
    ck=torch.load(path,weights_only=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);cfg=Config(**ck['config']);n=128
    m=MiniMoE(cfg,n);m.load_state_dict(ck['state']);m.eval()
    assert not (set(TEST34)&set(TRAIN34+TEST))
    train=source_data(root,TRAIN34,t,n);test=source_data(root,TEST34,t,n)
    g=torch.Generator().manual_seed(3435);held={k:v[torch.randperm(len(v),generator=g)[:8]] for k,v in test.items()}
    replay={k:pack(v,t) for k,v in corpus(1,80).items()};old={k:pack(v,t)[:8] for k,v in corpus(90,100).items()}
    math=[row(t,*q) for q in tasks('train')]
    def evaluation():return dict(new=assess(m,held),old=assess(m,old),prior=diagnostic(m,t,tasks('test')+tasks('paraphrase')),code=code_probe(m,t))
    before=evaluation();print('before',json.dumps(before),flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=.0002);counts=dict(code=0,docs=0,replay=0,math=0)
    for step in range(steps):
        m.train();b=torch.stack([rng.choice(train[k]) for k in ('code','docs')]);z,aux,_=m(b[:,:-1]);loss=F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux;counts['code']+=n;counts['docs']+=n
        r=torch.stack([rng.choice(v) for v in replay.values()]);z,aux,_=m(r[:,:-1]);loss+=F.cross_entropy(z.flatten(0,1),r[:,1:].reshape(-1))+.05*aux;counts['replay']+=r[:,1:].numel()
        x,y=batch([rng.choice(math) for _ in range(4)]);z,aux,_=m(x);loss+=.5*(F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*aux);counts['math']+=int((y!=-100).sum())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        print('step',step+1,float(loss.detach()),flush=True)
    after=evaluation();out.mkdir(parents=True,exist_ok=True);dest=out/'candidate.pt';torch.save(dict(ck,context=n,state=m.state_dict()),dest)
    clone=MiniMoE(cfg,n);clone.load_state_dict(torch.load(dest,weights_only=True)['state']);clone.eval();m.eval()
    with torch.no_grad():torch.testing.assert_close(m(b[:,:-1])[0],clone(b[:,:-1])[0])
    result=dict(scope='single seed, restricted expression probe, no general programming claim',params=sum(p.numel() for p in m.parameters()),context=n,steps=steps,targets=counts,train_modules=TRAIN34,test_modules=TEST34,train_windows={k:len(v) for k,v in train.items()},sources={k:sha(root/(k+'.py')) for k in TRAIN34+TEST34},license_sha256=sha(root/'LICENSE.txt'),base_sha256=sha(path),candidate_sha256=sha(dest),reload=True,before=before,after=after)
    (out/'results.json').write_text(json.dumps(result,indent=2));print('after',json.dumps(after),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=12,choices=range(1,301));p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));a=p.parse_args();run(a.checkpoint,a.out,a.steps,a.stdlib)
