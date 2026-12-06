"""Activation recomputation for full causal long-context training."""
import argparse,json,time,resource
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from model import UnicodeHybrid
from train43 import migrate
from train45 import example,last
from resume41 import digest,atomic

def remat_last(m,ids):
    if ids.ndim!=2 or not 0<ids.size(1)<=m.context:raise ValueError('invalid context')
    x=m.emb(ids);aux=[]
    for block in m.layers:
        x,a,_=checkpoint(block,x,use_reentrant=False);aux.append(a)
    return m.head(m.norm(x[:,-1])),torch.stack(aux).mean()

def probe(m,x):
    results=[]
    for fn in (last,remat_last):
        saved=0
        def pack(t):
            nonlocal saved
            saved+=t.numel()*t.element_size();return t
        m.zero_grad(set_to_none=True)
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            z,a=fn(m,x);loss=z.square().mean()+.05*a
        loss.backward();results.append((saved,z.detach(),{k:p.grad.detach().clone() for k,p in m.named_parameters() if p.grad is not None}))
    a,b=results;torch.testing.assert_close(a[1],b[1]);assert a[2].keys()==b[2].keys()
    for k in a[2]:torch.testing.assert_close(a[2][k],b[2][k],rtol=1e-5,atol=1e-6)
    m.zero_grad(set_to_none=True)
    return dict(length=x.size(1),plain_saved_bytes=a[0],remat_saved_bytes=b[0],max_logit_error=(a[1]-b[1]).abs().max().item(),max_gradient_error=max((a[2][k]-b[2][k]).abs().max().item() for k in a[2]))

@torch.no_grad()
def assess(m,t):
    m.eval();out={}
    for n in (128,1024):
        preds=[];correct=0
        for label in range(10):
            x,y=example(t,n,label,4610+label,True);z,_=last(m,torch.tensor([x]));p=int(z.argmax());preds.append(p);correct+=int(p==y)
        out[str(n)]=dict(correct=correct,n=10,distinct=len(set(preds)))
    return out

def run(path,out,expected,length):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('checkpoint digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True);t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,length);del ck
    m.train();p=probe(m,torch.tensor([example(t,1024,3,4601)[0]]));print('probe',p,flush=True)
    before=assess(m,t);print('before',before,flush=True)
    m.train();x,y=example(t,length,7,4620);x=torch.tensor([x]);y=torch.tensor([y]);old=m.emb.weight.detach().clone();tick=time.perf_counter()
    opt.zero_grad(set_to_none=True);z,a=remat_last(m,x);loss=F.cross_entropy(z,y)+.05*a;loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True);elapsed=time.perf_counter()-tick
    change=(m.emb.weight.detach()-old).abs().max().item();assert change>0
    print('step',float(loss.detach()),'seconds',elapsed,'change',change,flush=True)
    out.mkdir(parents=True,exist_ok=True);payload=dict(config=asdict(c),context=length,chars=t.chars,merges=t.bpe.merges,state=m.state_dict());atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train46=dict(step=1,base_sha256=expected)))
    after=assess(m,t)
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=length,steps=1,input_tokens=length,supervised_targets=1,probe=p,before=before,after=after,loss=float(loss.detach()),grad_norm=float(norm),embedding_max_change=change,seconds=elapsed,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--length',type=int,default=16384);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.length)
