"""Matched 512/1024 block ablation with bounded evaluation and new seeds."""
import argparse,json,time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate
from train50 import selected
from train51 import batch
from train53 import install
from train54 import chunks
from resume41 import digest,atomic
SCHEDULE=(128,1024,2048)
SEED=5555

@torch.inference_mode()
def assess(m,t,n):
    m.eval();out={}
    for held in (False,True):
        x,y=batch(t,n,55991,held);pred=[]
        for a,b in chunks(x,y):
            z,_=selected(m,a,torch.tensor([n-1]));pred.extend(z[:,0].argmax(-1).tolist())
        out[str(held)]=dict(correct=sum(p==v for p,v in zip(pred,y.tolist())),n=len(pred),distinct=len(set(pred)))
    return out

def load(path,block):
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);install(m,[block]*len(m.layers));return m,opt,c,t

def run(path,out,expected,block):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    m,opt,c,t=load(path,block)
    for g in opt.param_groups:g['lr']=.00015
    records=[];tick=time.perf_counter()
    for i,n in enumerate(SCHEDULE):
        x,y=batch(t,n,SEED+i);m.train();opt.zero_grad(set_to_none=True);total=0.
        for a,b in chunks(x,y):
            z,aux=selected(m,a,torch.tensor([n-1]),remat=True);loss=(F.cross_entropy(z[:,0],b)+.05*aux)*len(b)/len(y);loss.backward();total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        records.append(dict(step=i+1,length=n,targets=len(y),inputs=x.numel(),loss=total));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick;out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention53=dict(kind='layerwise-recent-dyadic',blocks=[block]*len(m.layers)))
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train55=dict(steps=len(records),seed=SEED,lr=.00015,base_sha256=expected)))
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,block=block,context=m.context,steps=len(records),targets=sum(r['targets'] for r in records),inputs=sum(r['inputs'] for r in records),seconds=elapsed,records=records,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'),base_sha256=expected)
    (out/'results.json').write_text(json.dumps(result,indent=2));print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--block',type=int,choices=(512,1024),required=True);p.add_argument('--expected-sha');p.add_argument('--out',type=Path);p.add_argument('--eval',type=int,choices=(128,512,1024,2048));a=p.parse_args()
    if a.eval:
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True);m,o,c,t=load(a.checkpoint,a.block);del o;print(json.dumps(assess(m,t,a.eval)))
    else:
        if a.out is None or a.expected_sha is None:p.error('training requires --out and --expected-sha')
        run(a.checkpoint,a.out,a.expected_sha,a.block)
