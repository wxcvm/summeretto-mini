"""Matched curriculum ablation: recent-dyadic block 64 versus 256."""
import argparse,json,time,sysconfig
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate
from train50 import restore,install,selected
from train51 import batch
from resume41 import digest,atomic
from vocab42 import measure

LENGTHS=(64,128,256,512,1024)
SEED=5252

@torch.inference_mode()
def assess(m,t):
    m.eval();out={}
    for n in LENGTHS:
        for held in (False,True):
            ok=0;loss=0.;preds=[]
            for seed in (52991,52992):
                x,y=batch(t,n,seed,held);z,_=selected(m,x,torch.tensor([n-1]));z=z[:,0];p=z.argmax(-1)
                ok+=int((p==y).sum());loss+=F.cross_entropy(z,y,reduction='sum').item();preds.extend(p.tolist())
            out[f'{n}/{held}']=dict(n=20,correct=ok,loss=loss/20,distinct=len(set(preds)))
    return out

def schedule(steps):
    return [(256,512,128,512)[i%4] for i in range(steps)]

def run(path,out,expected,block,steps):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,map_location='cpu',mmap=True);t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);restore(m,ck);del ck
    install(m,block);arch=dict(kind='recent-dyadic',block=block)
    root=Path(sysconfig.get_path('stdlib'));held=[(root/(k+'.py')).read_text(encoding='utf-8')[:512] for k in ('glob','fnmatch')]
    before=assess(m,t);source_before=measure(m,t,held);print('before',json.dumps(before),source_before,flush=True)
    for g in opt.param_groups:g['lr']=.0003
    records=[];tick=time.perf_counter()
    for i,n in enumerate(schedule(steps)):
        x,y=batch(t,n,SEED+i);m.train();z,a=selected(m,x,torch.tensor([n-1]));loss=F.cross_entropy(z[:,0],y)+.05*a
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        records.append(dict(step=i+1,length=n,targets=y.numel(),input_tokens=x.numel(),loss=float(loss.detach())));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick;out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention50=arch)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train52=dict(steps=steps,seed=SEED,lr=.0003,base_sha256=expected)))
    after=assess(m,t);source_after=measure(m,t,held)
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=m.context,block=block,steps=steps,targets=sum(r['targets'] for r in records),input_tokens=sum(r['input_tokens'] for r in records),seconds=elapsed,before=before,after=after,source_before=source_before,source_after=source_after,records=records,base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print('after',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--block',type=int,choices=(64,256),required=True);p.add_argument('--steps',type=int,default=12,choices=range(1,65));a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.block,a.steps)
