"""Dyadic causal history: logarithmic summary slots per block, not exact attention."""
import argparse, json, resource, time, types
from pathlib import Path
from dataclasses import asdict
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from model import UnicodeHybrid
from moe12 import MiniMoE
from budget11 import Config
from train43 import migrate
from train45 import example, last
from train46 import remat_last
from resume41 import atomic,digest


def spans(count):
    if count < 1: raise ValueError('invalid block count')
    slots=max(1,(count-1).bit_length()); lo=[]; hi=[]
    for i in range(count):
        a=[]; b=[]; end=i
        while end:
            start=end-(end & -end); a.append(start); b.append(end); end=start
        lo.append(a+[0]*(slots-len(a))); hi.append(b+[0]*(slots-len(b)))
    return torch.tensor(lo),torch.tensor(hi)


def dyadic_attention(self,x,block=128):
    if block<1:raise ValueError('invalid block')
    b,n,d=x.shape; h=self.h; D=self.d; nb=(n+block-1)//block; pad=nb*block-n
    q=self.rope(self.q(x).view(b,n,h,D).transpose(1,2))
    k=self.rope(self.k(x).view(b,n,self.kv,D).transpose(1,2)).repeat_interleave(h//self.kv,dim=1)
    v=self.v(x).view(b,n,self.kv,D).transpose(1,2).repeat_interleave(h//self.kv,dim=1)
    def split(a):return F.pad(a,(0,0,0,pad)).reshape(b,h,nb,block,D).transpose(1,2)
    q,k,v=map(split,(q,k,v));lo,hi=(a.to(x.device) for a in spans(nb));s=lo.shape[1]
    valid=hi>lo
    def bank(a):
        # Prefix sums of complete block means; the padded final block is never history.
        means=a.mean(3);prefix=torch.cat((torch.zeros_like(means[:,:1]),means.cumsum(1)),1)
        summaries=(prefix[:,hi]-prefix[:,lo])/(hi-lo).clamp_min(1)[None,:,:,None,None]
        summaries=summaries.transpose(2,3).to(a.dtype)
        return torch.cat((summaries,a),3).reshape(b*nb,h,s+block,D)
    local=torch.ones(block,block,dtype=torch.bool,device=x.device).tril()
    mask=torch.cat((valid[:,None,:].expand(nb,block,s),local[None].expand(nb,block,block)),dim=-1)
    mask=mask[None].expand(b,nb,block,s+block).reshape(b*nb,1,block,s+block)
    z=F.scaled_dot_product_attention(q.reshape(b*nb,h,block,D),bank(k),bank(v),attn_mask=mask)
    return self.o(z.reshape(b,nb,h,block,D).transpose(2,3).reshape(b,nb*block,d)[:,:n])


def install(m,block):
    for layer in m.layers:
        def forward(self,x):return dyadic_attention(self,x,block)
        layer.attn.forward=types.MethodType(forward,layer.attn)


def remat_experts(m,chunk=2048):
    if chunk<1:raise ValueError('invalid expert chunk')
    for layer in m.layers:
        for expert in layer.moe.experts:
            original=expert.forward
            def forward(x,fn=original):
                if not torch.is_grad_enabled() or x.ndim!=2:return fn(x)
                return torch.cat([checkpoint(fn,part,use_reentrant=False) for part in x.split(chunk)],0)
            expert.forward=forward


def restore_architecture(m,ck):
    meta=ck.get('attention49')
    if meta is not None:
        if meta.get('kind')!='dyadic-causal' or not isinstance(meta.get('block'),int) or meta['block']<1:raise ValueError('unsupported attention49 metadata')
        install(m,meta['block'])
    elif 'attention48' in ck:
        from train48 import install as install48
        meta=ck['attention48']
        if meta.get('kind')!='causal-pooled' or not isinstance(meta.get('block'),int) or meta['block']<1:raise ValueError('unsupported attention48 metadata')
        install48(m,meta['block'])
    else:raise ValueError('missing architecture metadata')
    return m


def budget(n,block):
    if min(n,block)<1:raise ValueError('invalid size')
    widths=[min(block,n-i) for i in range(0,n,block)];nb=len(widths);s=max(1,(nb-1).bit_length())
    local=sum(w*(w+1)//2 for w in widths)
    return dict(dense=n*(n+1)//2,pooled=local+sum(i*w for i,w in enumerate(widths)),dyadic=local+sum(i.bit_count()*w for i,w in enumerate(widths)),max_summary_slots=s,dyadic_rectangular=nb*block*(block+s))


def run(path,out,expected,length,block):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('checkpoint digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,length);restore_architecture(m,ck);del ck
    install(m,block);remat_experts(m);m.train();x,y=example(t,length,4,4920);x=torch.tensor([x]);y=torch.tensor([y]);old=m.emb.weight.detach().clone();tick=time.perf_counter()
    opt.zero_grad(set_to_none=True);z,a=remat_last(m,x);loss=F.cross_entropy(z,y)+.05*a;loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
    elapsed=time.perf_counter()-tick;change=(m.emb.weight.detach()-old).abs().max().item();assert change>0
    print('update',elapsed,float(loss.detach()),change,flush=True)
    out.mkdir(parents=True,exist_ok=True);payload=dict(config=asdict(c),context=length,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention49=dict(kind='dyadic-causal',block=block));atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train49=dict(step=1,base_sha256=expected)))
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=length,block=block,steps=1,targets=1,budget=budget(length,block),seconds=elapsed,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,loss=float(loss.detach()),grad_norm=float(norm),embedding_max_change=change,base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--length',type=int,default=65536);p.add_argument('--block',type=int,default=128);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.length,a.block)
