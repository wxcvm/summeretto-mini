"""Candidate likelihood ranking versus unrestricted numeric generation."""
import argparse, hashlib, json, random, re
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid, batch
from train24 import row, score, tasks
from train25 import examples
from train27 import fresh_pairs
from pretrain10 import corpus
from train12 import pack, evaluate

def splits():
    train, prior = fresh_pairs()
    excluded = set(prior) | {tuple(sorted(map(int,re.findall(r'\d+',q)))) for g in examples('test').values() for q,_ in g}
    held = [(a,b) for a in range(10,100) for b in range(a+1,100) if (a+b)%5==0 and (a,b) not in excluded]
    random.Random(2801).shuffle(held)
    return train, held[:32]

def question(a,b,minimum=False,held=False):
    label='较小' if minimum else '较大'
    q=f'{a}和{b}，{label}的是？' if held else f'比较{a}与{b}，输出{label}数字：'
    return q,str(min(a,b) if minimum else max(a,b)),str(max(a,b) if minimum else min(a,b))

def candidate_scores(model,t,items):
    x,y=batch([row(t,q,v) for q,a,b in items for v in (a,b)])
    z,aux,_=model(x); mask=y!=-100
    lp=z.float().log_softmax(-1).gather(-1,y.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)
    return (lp*mask).sum(-1).reshape(-1,2),aux,mask.sum(-1).reshape(-1,2)

@torch.inference_mode()
def assess(m,t,held,old):
    m.eval(); out={}
    for minimum in (False,True):
        items=[question(a,b,minimum,True) for x,y in held for a,b in ((x,y),(y,x))]
        margins=[]
        for i in range(0,len(items),8):
            s,_,_=candidate_scores(m,t,items[i:i+8]);margins.extend((s[:,0]-s[:,1]).tolist())
        g=score(m,t,[(q,a) for q,a,b in items]);g.update(choice=sum(v>0 for v in margins),ties=sum(v==0 for v in margins));out['min' if minimum else 'max']=g
    return dict(fresh=out,prior=score(m,t,tasks('test')+tasks('paraphrase')),retention={k:v['loss'] for k,v in evaluate(m,old).items()})

def run(path,out,steps):
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=True)
    c=torch.load(path,weights_only=True,map_location='cpu');t=UnicodeHybrid(c['chars'],c['merges']);cfg=Config(**c['config'])
    train,held=splits();old={k:pack(v,t) for k,v in corpus(90,100).items()};replay={k:pack(v,t) for k,v in corpus(1,80).items()};prior=[row(t,*v) for v in tasks('train')]
    results=[]
    for weight in (0.,1.):
        torch.manual_seed(2828);rng=random.Random(2828);m=MiniMoE(cfg,c['context']);m.load_state_dict(c['state']);before=assess(m,t,held,old) if not results else results[0]['before'];opt=torch.optim.AdamW(m.parameters(),lr=.0007)
        for step in range(steps):
            m.train();items=[]
            for i in range(8):
                a,b=rng.choice(train)
                if rng.randrange(2):a,b=b,a
                items.append(question(a,b,bool(i%2)))
            s,aux,n=candidate_scores(m,t,items);loss=-s[:,0].sum()/n[:,0].sum()+.05*aux+weight*F.softplus(s[:,1]-s[:,0]).mean()
            x,y=batch([rng.choice(prior) for _ in range(4)]);z,aux,_=m(x);loss+=.5*(F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*aux)
            b=torch.stack([rng.choice(v) for v in replay.values()]);z,aux,_=m(b[:,:-1]);loss+=.5*(F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        after=assess(m,t,held,old);dest=out/f'candidate-{weight}.pt';torch.save(dict(c,state=m.state_dict()),dest)
        r=dict(weight=weight,steps=steps,before=before,after=after,sha256=hashlib.sha256(dest.read_bytes()).hexdigest());results.append(r);print(json.dumps(r),flush=True)
    data=dict(scope='synthetic two-candidate comparison; both input orders; one seed; choice is constrained, not free generation',params=sum(p.numel() for p in m.parameters()),base_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),held_pairs=len(held),runs=results)
    (out/'results.json').write_text(json.dumps(data,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=24,choices=range(1,301));a=p.parse_args();run(a.checkpoint,a.out,a.steps)
