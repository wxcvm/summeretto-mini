"""Experimental block-local attention with causal pooled history, not exact SDPA."""
import argparse, json, resource, time, types
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate
from train45 import example, last
from train46 import remat_last
from resume41 import atomic, digest


def pooled_attention(self, x, block=256):
    if block < 1: raise ValueError('invalid block size')
    b,n,d=x.shape; h=self.h; D=self.d; nb=(n+block-1)//block; pad=nb*block-n
    q=self.rope(self.q(x).view(b,n,h,D).transpose(1,2))
    k=self.rope(self.k(x).view(b,n,self.kv,D).transpose(1,2)).repeat_interleave(h//self.kv,dim=1)
    v=self.v(x).view(b,n,self.kv,D).transpose(1,2).repeat_interleave(h//self.kv,dim=1)
    def split(a):
        return F.pad(a,(0,0,0,pad)).reshape(b,h,nb,block,D).transpose(1,2)
    q,k,v=map(split,(q,k,v))
    # Only complete, strictly earlier blocks may be summarized. The final partial block is never visible as history.
    def bank(a):
        summary=a.mean(dim=3).transpose(1,2)[:,None].expand(b,nb,h,nb,D)
        return torch.cat((summary,a),dim=3).reshape(b*nb,h,nb+block,D)
    history=torch.arange(nb,device=x.device)[None,:]<torch.arange(nb,device=x.device)[:,None]
    local=torch.ones(block,block,dtype=torch.bool,device=x.device).tril()
    mask=torch.cat((history[:,None,:].expand(nb,block,nb),local[None].expand(nb,block,block)),dim=-1)
    mask=mask[None].expand(b,nb,block,nb+block).reshape(b*nb,1,block,nb+block)
    z=F.scaled_dot_product_attention(q.reshape(b*nb,h,block,D),bank(k),bank(v),attn_mask=mask)
    z=z.reshape(b,nb,h,block,D).transpose(2,3).reshape(b,nb*block,d)[:,:n]
    return self.o(z)


def install(m,block):
    for layer in m.layers:
        def forward(self,x):return pooled_attention(self,x,block)
        layer.attn.forward=types.MethodType(forward,layer.attn)


def pair_budget(n,block):
    if n<1 or block<1:raise ValueError('invalid size')
    lengths=[min(block,n-i) for i in range(0,n,block)]
    return dict(dense=n*(n+1)//2,pooled=sum(w*(w+1)//2+i*w for i,w in enumerate(lengths)))


@torch.inference_mode()
def assess(m,t):
    m.eval();out={}
    for n in (128,1024):
        preds=[];ok=0
        for i in range(10):
            x,y=example(t,n,i,4810+i,True);z,_=last(m,torch.tensor([x]));p=int(z.argmax());ok+=p==y;preds.append(p)
        out[str(n)]=dict(correct=ok,n=10,distinct=len(set(preds)))
    return out


def run(path,out,expected,length=32768,block=256):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('checkpoint digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,map_location='cpu',mmap=True);t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,length);del ck
    baseline=assess(m,t);install(m,block);before=assess(m,t);print('before',baseline,before,flush=True)
    m.train();x,y=example(t,length,8,4820);x=torch.tensor([x]);y=torch.tensor([y]);old=m.emb.weight.detach().clone();tick=time.perf_counter()
    opt.zero_grad(set_to_none=True);z,a=remat_last(m,x);loss=F.cross_entropy(z,y)+.05*a;loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
    elapsed=time.perf_counter()-tick;change=(m.emb.weight.detach()-old).abs().max().item();assert change>0
    print('update',elapsed,float(loss.detach()),change,flush=True)
    out.mkdir(parents=True,exist_ok=True);payload=dict(config=asdict(c),context=length,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention48=dict(kind='causal-pooled',block=block));atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train48=dict(step=1,base_sha256=expected)))
    after=assess(m,t)
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=length,block=block,steps=1,targets=1,baseline=baseline,before=before,after=after,pair_budget=pair_budget(length,block),seconds=elapsed,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,loss=float(loss.detach()),grad_norm=float(norm),embedding_max_change=change,base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--length',type=int,default=32768);p.add_argument('--block',type=int,default=256);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.length,a.block)
