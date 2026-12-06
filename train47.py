"""Query-chunked exact causal attention; optional activation recomputation."""
import argparse,json,time,resource,types
from pathlib import Path
from dataclasses import asdict
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate
from train45 import example,last
from train46 import remat_last
from resume41 import digest,atomic


def chunked_attention(self,x,chunk=512):
    if chunk<1:raise ValueError('invalid chunk')
    b,n,d=x.shape
    q=self.rope(self.q(x).view(b,n,self.h,self.d).transpose(1,2))
    k=self.rope(self.k(x).view(b,n,self.kv,self.d).transpose(1,2)).repeat_interleave(self.h//self.kv,dim=1)
    v=self.v(x).view(b,n,self.kv,self.d).transpose(1,2).repeat_interleave(self.h//self.kv,dim=1)
    parts=[]
    for start in range(0,n,chunk):
        end=min(start+chunk,n)
        mask=torch.arange(end,device=x.device)[None,:]<=torch.arange(start,end,device=x.device)[:,None]
        parts.append(F.scaled_dot_product_attention(q[:,:,start:end],k[:,:,:end],v[:,:,:end],attn_mask=mask))
    return self.o(torch.cat(parts,dim=2).transpose(1,2).reshape(b,n,d))


def install(m,chunk):
    for block in m.layers:
        def forward(self,x):return chunked_attention(self,x,chunk)
        block.attn.forward=types.MethodType(forward,block.attn)


def compare(m,x,chunk):
    rows=[];original=[b.attn.forward for b in m.layers]
    try:
        for use_chunk in (False,True):
            if use_chunk:install(m,chunk)
            m.zero_grad(set_to_none=True);tick=time.perf_counter();z,a=last(m,x);(z.square().mean()+.05*a).backward()
            rows.append((z.detach(),{k:p.grad.detach().clone() for k,p in m.named_parameters() if p.grad is not None},time.perf_counter()-tick))
        a,b=rows;torch.testing.assert_close(a[0],b[0],atol=2e-5,rtol=2e-5);assert a[1].keys()==b[1].keys()
        for k in a[1]:torch.testing.assert_close(a[1][k],b[1][k],atol=2e-5,rtol=2e-4)
        return dict(length=x.size(1),chunk=chunk,max_logit_error=(a[0]-b[0]).abs().max().item(),max_gradient_error=max((a[1][k]-b[1][k]).abs().max().item() for k in a[1]),plain_seconds=a[2],chunked_seconds=b[2])
    finally:
        for block,fn in zip(m.layers,original):block.attn.forward=fn
        m.zero_grad(set_to_none=True)


def run(path,out,expected,length,chunk,use_chunked=False):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('checkpoint digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,length);del ck
    m.train();p=compare(m,torch.tensor([example(t,1024,3,4701)[0]]),chunk);print('probe',p,flush=True)
    # Use native SDPA plus rematerialization for long training; explicit query chunks
    # are an independently tested alternative, not assumed faster or lower RSS.
    if use_chunked:install(m,chunk)
    x,y=example(t,length,8,4720);x=torch.tensor([x]);y=torch.tensor([y]);old=m.emb.weight.detach().clone();tick=time.perf_counter()
    opt.zero_grad(set_to_none=True);z,a=remat_last(m,x);loss=F.cross_entropy(z,y)+.05*a;loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True);elapsed=time.perf_counter()-tick
    change=(m.emb.weight.detach()-old).abs().max().item();assert change>0
    print('step',float(loss.detach()),elapsed,change,flush=True)
    out.mkdir(parents=True,exist_ok=True);payload=dict(config=asdict(c),context=length,chars=t.chars,merges=t.bpe.merges,state=m.state_dict());atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train47=dict(step=1,base_sha256=expected)))
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=length,steps=1,input_tokens=length,supervised_targets=1,probe=p,training_attention=('query-chunked SDPA' if use_chunked else 'native SDPA')+' + activation recomputation',loss=float(loss.detach()),grad_norm=float(norm),embedding_max_change=change,seconds=elapsed,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--length',type=int,default=32768);p.add_argument('--chunk',type=int,default=512);p.add_argument('--chunked',action='store_true');a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.length,a.chunk,a.chunked)
