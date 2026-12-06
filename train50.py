"""Exact recent block + dyadic older history; sparse supervised positions."""
import argparse,json,random,resource,time,types
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from model import UnicodeHybrid
from moe12 import MiniMoE
from budget11 import Config
from train43 import migrate
from train45 import example
from train49 import spans,remat_experts,restore_architecture
from resume41 import digest,atomic

def recent_attention(self,x,block=64):
    if block<1:raise ValueError('invalid block')
    b,n,d=x.shape;h=self.h;D=self.d;nb=(n+block-1)//block;pad=nb*block-n
    q=self.rope(self.q(x).view(b,n,h,D).transpose(1,2))
    k=self.rope(self.k(x).view(b,n,self.kv,D).transpose(1,2)).repeat_interleave(h//self.kv,dim=1)
    v=self.v(x).view(b,n,self.kv,D).transpose(1,2).repeat_interleave(h//self.kv,dim=1)
    def split(a):return F.pad(a,(0,0,0,pad)).reshape(b,h,nb,block,D).transpose(1,2)
    q,k,v=map(split,(q,k,v));lo,hi=(a.to(x.device) for a in spans(nb));lo=torch.cat((lo[:1],lo[:-1]),0);hi=torch.cat((hi[:1],hi[:-1]),0);s=lo.shape[1]
    def bank(a):
        means=a.mean(3);prefix=torch.cat((torch.zeros_like(means[:,:1]),means.cumsum(1)),1)
        summary=((prefix[:,hi]-prefix[:,lo])/(hi-lo).clamp_min(1)[None,:,:,None,None]).transpose(2,3).to(a.dtype)
        prev=torch.cat((torch.zeros_like(a[:,:1]),a[:,:-1]),1)
        return torch.cat((summary,prev,a),3).reshape(b*nb,h,s+2*block,D)
    history=(hi>lo)[:,None,:].expand(nb,block,s)
    prev=(torch.arange(nb,device=x.device)>0)[:,None,None].expand(nb,block,block)
    local=torch.ones(block,block,dtype=torch.bool,device=x.device).tril()[None].expand(nb,block,block)
    mask=torch.cat((history,prev,local),-1)[None].expand(b,nb,block,s+2*block).reshape(b*nb,1,block,s+2*block)
    z=F.scaled_dot_product_attention(q.reshape(b*nb,h,block,D),bank(k),bank(v),attn_mask=mask)
    return self.o(z.reshape(b,nb,h,block,D).transpose(2,3).reshape(b,nb*block,d)[:,:n])

def install(m,block):
    for layer in m.layers:
        def forward(self,x):return recent_attention(self,x,block)
        layer.attn.forward=types.MethodType(forward,layer.attn)
    return m

def restore(m,ck):
    if 'attention50' not in ck:return restore_architecture(m,ck)
    meta=ck['attention50']
    if meta.get('kind')!='recent-dyadic' or type(meta.get('block')) is not int or meta['block']<1:raise ValueError('invalid attention50 metadata')
    return install(m,meta['block'])

def selected(m,ids,positions,remat=False):
    if ids.ndim!=2 or not 0<ids.size(1)<=m.context or positions.ndim!=1 or not len(positions) or int(positions.min())<0 or int(positions.max())>=ids.size(1):raise ValueError('invalid inputs')
    x=m.emb(ids);aux=[]
    for layer in m.layers:
        x,a,_=checkpoint(layer,x,use_reentrant=False) if remat else layer(x);aux.append(a)
    return m.head(m.norm(x[:,positions])),torch.stack(aux).mean()

def sequence(t,length,segment,seed,held=False):
    if segment<64 or length%segment:raise ValueError('invalid segment')
    rng=random.Random(seed);labels=[];ids=[];pos=[];targets=[]
    for i in range(length//segment):
        label=rng.randrange(10);x,y=example(t,segment,label,rng.randrange(1<<30),held)
        ids.extend(x);pos.append(len(ids)-1);targets.append(y);labels.append(label)
    return torch.tensor([ids]),torch.tensor(pos),torch.tensor([targets]),labels

@torch.inference_mode()
def assess(m,t,segment=1024):
    m.eval();x,p,y,labels=sequence(t,segment*10,segment,5099,True);z,_=selected(m,x,p);pred=z.argmax(-1)
    return dict(correct=int((pred==y).sum()),n=y.numel(),distinct=int(pred.unique().numel()),labels=labels,predictions=t.decode(pred[0].tolist(),errors='replace'))

def run(path,out,expected,length,block,segment):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,length);restore(m,ck);del ck
    baseline=assess(m,t);install(m,block);before=assess(m,t);print('baseline',baseline,'before',before,flush=True)
    remat_experts(m,1024);m.train();x,p,y,_=sequence(t,length,segment,5050);old=m.emb.weight.detach().clone();tick=time.perf_counter()
    opt.zero_grad(set_to_none=True);z,a=selected(m,x,p,True);loss=F.cross_entropy(z.flatten(0,1),y.flatten())+.05*a;loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
    elapsed=time.perf_counter()-tick;change=(m.emb.weight.detach()-old).abs().max().item();assert change>0
    print('update',elapsed,float(loss.detach()),change,flush=True)
    out.mkdir(parents=True,exist_ok=True);payload=dict(config=asdict(c),context=length,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention50=dict(kind='recent-dyadic',block=block));atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train50=dict(step=1,base_sha256=expected,segment=segment,seed=5050)))
    after=assess(m,t);result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=length,block=block,segment=segment,targets=y.numel(),steps=1,baseline=baseline,before=before,after=after,seconds=elapsed,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,loss=float(loss.detach()),grad_norm=float(norm),embedding_max_change=change,base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--length',type=int,default=131072);p.add_argument('--block',type=int,default=64);p.add_argument('--segment',type=int,default=8192);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.length,a.block,a.segment)
