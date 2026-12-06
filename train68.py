"""Bounded resumable pretraining on the inherited 103M model."""
import argparse,json,random,sysconfig,time
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train64 import load,named_trainable
from train43 import chinese
from train51 import batch
from train50 import selected
from train54 import chunks
from train57 import snippets
from resume41 import atomic,digest
from vocab42 import measure

TRAIN=('difflib','configparser','collections/__init__','enum')
HELD=('pprint','fractions')
SEED=6868
LR=.000075

def manifest(root):
    return dict(seed=SEED,lr=LR,threads=2,torch=str(torch.__version__),sources={k:digest(root/(k+'.py')) for k in TRAIN+HELD},recipe='source/source/zh/source/source/recall128',version=1)

def check_cursor(ck,spec):
    if 'train68' not in ck:return 0,[]
    meta=ck['train68'];step=meta['next_step'];records=meta['records']
    if meta['manifest']!=spec or type(step) is not int or step<0 or len(records)!=step or [r['step'] for r in records]!=list(range(1,step+1)):raise ValueError('resume manifest or cursor mismatch')
    return step,list(records)

def sample(t,pool,zh,i):
    r=random.Random(SEED+i);domain=('source','source','zh','source','source','recall')[i%6]
    if domain=='recall':
        x,y=batch(t,128,SEED+i);return domain,x,y
    text=r.choice(pool) if domain=='source' else ''.join(r.sample(zh,4))
    ids=t.encode(text,bos=True)[:257];x=torch.tensor([ids[:-1]]);y=torch.tensor([ids[1:]])
    return domain,x,y

def update(m,opt,domain,x,y):
    m.train();opt.zero_grad(set_to_none=True)
    if domain=='recall':
        total=0.
        for a,b in chunks(x,y):
            z,aux=selected(m,a,torch.tensor([x.size(1)-1]),remat=True);loss=(F.cross_entropy(z[:,0],b)+.05*aux)*len(b)/len(y);loss.backward();total+=float(loss.detach())
    else:
        z,aux,_=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten())+.05*aux;loss.backward();total=float(loss.detach())
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
    return total

def run(path,out,expected,steps):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('checkpoint hash mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    root=Path(sysconfig.get_path('stdlib'));spec=manifest(root)
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');start,records=check_cursor(ck,spec);t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,n=load(ck)
    payload={k:ck[k] for k in ('config','context','chars','merges','attention53')};meta=dict(ck['train64']);del ck
    if start==0:
        for g in opt.param_groups:g['lr']=LR
    elif any(g['lr']!=LR for g in opt.param_groups):raise ValueError('LR mismatch')
    frozen={k:p.detach().clone() for k,p in m.named_parameters() if not p.requires_grad};slots=len(opt.state)
    pool=[s for k in TRAIN for s in snippets((root/(k+'.py')).read_text(encoding='utf-8'))];zh=list(chinese());r=random.Random(68699)
    held=[s for k in HELD for s in r.sample(snippets((root/(k+'.py')).read_text(encoding='utf-8')),2)];heldzh=r.sample(list(chinese(True)),8)
    with torch.inference_mode():before={k:measure(m,t,v) for k,v in {'source':held,'zh':heldzh}.items()}
    tick=time.perf_counter()
    for i in range(start,start+steps):
        domain,x,y=sample(t,pool,zh,i);loss=update(m,opt,domain,x,y)
        records.append(dict(step=i+1,domain=domain,inputs=x.numel(),targets=y.numel(),loss=loss));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick
    assert all(torch.equal(p,frozen[k]) for k,p in m.named_parameters() if k in frozen)
    payload['state']=m.state_dict();out.mkdir(parents=True,exist_ok=True)
    meta.update(names=[k for k,p in named_trainable(m)],frozen_prefix=n)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train64=meta,train68=dict(next_step=start+steps,manifest=spec,records=records,parent_sha256=expected)))
    with torch.inference_mode():after={k:measure(m,t,v) for k,v in {'source':held,'zh':heldzh}.items()}
    result=dict(params=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),vocab=t.vocab,start=start,steps=steps,next_step=start+steps,inputs=sum(r['inputs'] for r in records[start:]),targets=sum(r['targets'] for r in records[start:]),seconds=elapsed,before=before,after=after,slots_before=slots,slots_after=len(opt.state),frozen_unchanged=True,records=records,manifest=spec,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=6,choices=range(1,65));a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.steps)
