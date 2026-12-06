"""Matched arithmetic curriculum: direct answers versus auxiliary digit tasks."""
import argparse,json,random,time
from pathlib import Path
from dataclasses import asdict
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate
from train53 import restore
from train58 import fast_recent,pairs,question,math_rows,evaluate,recall
from train60 import freeze_nonexperts
from resume41 import atomic,digest

SEED=6262

def component(a,b,kind):
    u=a%10+b%10
    if kind==0:return f'{a%10}+{b%10}的个位是：',str(u%10)
    if kind==1:return f'{a%10}+{b%10}的进位是：',str(u//10)
    if kind==2:return f'{a//10}+{b//10}+{u//10}=',str(a//10+b//10+u//10)
    raise ValueError('invalid component')

def examples(rng,i,structured):
    direct=rng.sample(pairs(False,2),8)
    extra=rng.sample(pairs(False,2),8)
    return [question(a,b) for a,b in direct]+[(component(a,b,i%3) if structured else question(a,b)) for a,b in extra]

def run(path,out,expected,structured,steps):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);restore(m,ck);arch=ck['attention53'];del ck
    fast_recent(m,arch['blocks']);frozen=freeze_nonexperts(m);rng=random.Random(SEED)
    for g in opt.param_groups:g['lr']=.000075
    records=[];tick=time.perf_counter()
    for i in range(steps):
        x,y=math_rows(t,examples(rng,i,structured));m.train();opt.zero_grad(set_to_none=True)
        z,a,_=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*a;loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        records.append(dict(step=i+1,inputs=x.numel(),targets=int((y!=-100).sum()),loss=float(loss.detach())))
    elapsed=time.perf_counter()-tick
    assert all(torch.equal(p,frozen[n]) for n,p in m.named_parameters() if n in frozen)
    out.mkdir(parents=True,exist_ok=True);payload=dict(config=asdict(c),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention53=arch)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train62=dict(structured=structured,steps=steps,seed=SEED,freeze='nonexperts',base_sha256=expected)))
    result=dict(params=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),vocab=t.vocab,steps=steps,structured=structured,inputs=sum(r['inputs'] for r in records),targets=sum(r['targets'] for r in records),seconds=elapsed,records=records,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'),base_sha256=expected,frozen_unchanged=True)
    (out/'results.json').write_text(json.dumps(result,indent=2));print('saved',elapsed,flush=True)
    result.update(arithmetic=evaluate(m,t),recall=recall(m,t));(out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print({k:v['exact'] for k,v in result['arithmetic'].items()},result['recall'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--structured',action='store_true');p.add_argument('--steps',type=int,default=32);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.structured,a.steps)
