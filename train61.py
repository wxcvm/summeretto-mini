"""Matched one-sided gradient projection against retrieval rehearsal."""
import argparse,json,random,time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate
from train53 import restore
from train50 import selected
from train51 import batch
from train54 import chunks
from train58 import fast_recent,pairs,question,math_rows,evaluate,recall
from train60 import freeze_nonexperts
from resume41 import atomic,digest
SEED=6161

def dot(a,b):
    return sum(float((x*y).sum()) for x,y in zip(a,b) if x is not None and y is not None)

def combine(a,b,project):
    ab=dot(a,b);bb=dot(b,b);coef=min(ab,0.)/bb if project and bb>0 else 0.
    c=[None if x is None and y is None else ((0 if x is None else x)+(0 if y is None else (1-coef)*y))*.5 for x,y in zip(a,b)]
    return c,dict(dot=ab,reference_norm_sq=bb,coefficient=coef,combined_dot=dot(c,b))

def run(path,out,expected,project,steps):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);restore(m,ck);arch=ck['attention53'];del ck;fast_recent(m,arch['blocks']);frozen=freeze_nonexperts(m)
    ps=[p for p in m.parameters() if p.requires_grad];rng=random.Random(SEED)
    for g in opt.param_groups:g['lr']=.000075
    records=[];tick=time.perf_counter();m.train()
    for i in range(steps):
        x,y=math_rows(t,[question(a,b) for a,b in rng.sample(pairs(False,1 if i%2==0 else 2),8)])
        opt.zero_grad(set_to_none=True);z,aux,_=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*aux;loss.backward();ag=[p.grad.detach().clone() if p.grad is not None else None for p in ps];al=float(loss.detach());del z,aux,loss
        opt.zero_grad(set_to_none=True);n=(128,512,2048)[i%3];r,s=batch(t,n,SEED+i);rl=0.
        for aa,bb in chunks(r,s):
            z,aux=selected(m,aa,torch.tensor([n-1]),remat=True);loss=(F.cross_entropy(z[:,0],bb)+.05*aux)*len(bb)/len(s);loss.backward();rl+=float(loss.detach())
        bg=[p.grad for p in ps];combined,stats=combine(ag,bg,project)
        for p,g in zip(ps,combined):p.grad=g
        torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True);del ag,bg,combined
        records.append(dict(step=i+1,length=n,inputs=x.numel()+r.numel(),targets=int((y!=-100).sum())+s.numel(),addition_loss=al,recall_loss=rl,**stats));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick
    assert all(torch.equal(p,frozen[name]) for name,p in m.named_parameters() if name in frozen)
    out.mkdir(parents=True,exist_ok=True);payload=dict(config=asdict(c),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention53=arch)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train61=dict(project=project,steps=steps,seed=SEED,base_sha256=expected,freeze='nonexperts')))
    result=dict(params=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in ps),vocab=t.vocab,project=project,steps=steps,inputs=sum(r['inputs'] for r in records),targets=sum(r['targets'] for r in records),seconds=elapsed,records=records,frozen_unchanged=True,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'),base_sha256=expected)
    (out/'results.json').write_text(json.dumps(result,indent=2));print('saved',flush=True)
    result.update(arithmetic=evaluate(m,t),recall=recall(m,t));(out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('eval', {k:v['exact'] for k,v in result['arithmetic'].items()},result['recall'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--project',action='store_true');p.add_argument('--steps',type=int,default=6);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.project,a.steps)
