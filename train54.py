"""Matched all-512 versus hybrid ablation, with 2048-token evaluation."""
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
from resume41 import digest,atomic

SCHEDULE=(256,1024,2048,1024)
LENGTHS=(128,512,1024,2048)

def chunks(x,y):
    return zip(x.split(2),y.split(2))

@torch.inference_mode()
def assess(m,t,lengths=LENGTHS):
    m.eval();out={}
    for n in lengths:
        for held in (False,True):
            ok=0;preds=[]
            for seed in (54991,54992):
                x,y=batch(t,n,seed,held)
                for a,b in chunks(x,y):
                    z,_=selected(m,a,torch.tensor([n-1]));p=z[:,0].argmax(-1);ok+=int((p==b).sum());preds.extend(p.tolist())
            out[f'{n}/{held}']=dict(correct=ok,n=len(preds),distinct=len(set(preds)))
    return out

def run(path,out,expected,blocks):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);del ck
    install(m,blocks);arch=dict(kind='layerwise-recent-dyadic',blocks=blocks)
    for g in opt.param_groups:g['lr']=.0003
    records=[];tick=time.perf_counter()
    for i,n in enumerate(SCHEDULE):
        x,y=batch(t,n,5454+i);m.train();opt.zero_grad(set_to_none=True);loss_total=0.
        for a,b in chunks(x,y):
            z,aux=selected(m,a,torch.tensor([n-1]),remat=True);loss=(F.cross_entropy(z[:,0],b)+.05*aux)*len(b)/len(y);loss.backward();loss_total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        records.append(dict(step=i+1,length=n,targets=len(y),input_tokens=x.numel(),loss=loss_total));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick;out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention53=arch)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train54=dict(steps=len(records),seed=5454,lr=.0003,base_sha256=expected)))
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=m.context,blocks=blocks,steps=len(records),targets=sum(r['targets'] for r in records),input_tokens=sum(r['input_tokens'] for r in records),seconds=elapsed,records=records,base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print('saved',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--blocks',type=int,nargs='+',required=True);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.blocks)
