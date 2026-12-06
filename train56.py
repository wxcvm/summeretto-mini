"""Learned content-weighted dyadic summaries, compared against uniform pooling."""
import argparse,json,time,types
from dataclasses import asdict
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from model import UnicodeHybrid
from budget11 import Config
from moe12 import MiniMoE
from train43 import migrate
from train49 import spans
from train50 import selected
from train51 import batch
from train54 import chunks
from resume41 import digest,atomic
BLOCK=256
SCHEDULE=(256,768,1024,1024,768,1024)


def attention(self,x,block):
    b,n,d=x.shape;h=self.h;D=self.d;nb=(n+block-1)//block;pad=nb*block-n
    q=self.rope(self.q(x).view(b,n,h,D).transpose(1,2))
    k=self.rope(self.k(x).view(b,n,self.kv,D).transpose(1,2)).repeat_interleave(h//self.kv,dim=1)
    v=self.v(x).view(b,n,self.kv,D).transpose(1,2).repeat_interleave(h//self.kv,dim=1)
    w=(v.float()*self.salience[None,:,None,:]).sum(-1).clamp(-5,5).exp()
    def split(a):return F.pad(a,(0,0,0,pad)).reshape(b,h,nb,block,D).transpose(1,2)
    q,k,v=map(split,(q,k,v));w=F.pad(w,(0,pad)).reshape(b,h,nb,block).transpose(1,2)[...,None]
    lo,hi=(a.to(x.device) for a in spans(nb));lo=torch.cat((lo[:1],lo[:-1]),0);hi=torch.cat((hi[:1],hi[:-1]),0);s=lo.shape[1]
    def sums(a):
        p=torch.cat((torch.zeros_like(a[:,:1]),a.cumsum(1)),1)
        return p[:,hi]-p[:,lo]
    mass=sums(w.sum(3)).clamp_min(1e-6)
    def bank(a):
        summary=(sums((a.float()*w).sum(3))/mass).transpose(2,3).to(a.dtype)
        prev=torch.cat((torch.zeros_like(a[:,:1]),a[:,:-1]),1)
        return torch.cat((summary,prev,a),3).reshape(b*nb,h,s+2*block,D)
    history=(hi>lo)[:,None,:].expand(nb,block,s)
    prev=(torch.arange(nb,device=x.device)>0)[:,None,None].expand(nb,block,block)
    local=torch.ones(block,block,dtype=torch.bool,device=x.device).tril()[None].expand(nb,block,block)
    mask=torch.cat((history,prev,local),-1)[None].expand(b,nb,block,s+2*block).reshape(b*nb,1,block,s+2*block)
    z=F.scaled_dot_product_attention(q.reshape(b*nb,h,block,D),bank(k),bank(v),attn_mask=mask)
    return self.o(z.reshape(b,nb,h,block,D).transpose(2,3).reshape(b,nb*block,d)[:,:n])


def install(m,block,learn):
    if type(block) is not int or block<1:raise ValueError('invalid block')
    for layer in m.layers:
        a=layer.attn
        if not hasattr(a,'salience'):
            a.register_parameter('salience',nn.Parameter(torch.zeros(a.h,a.d,device=a.q.weight.device,dtype=torch.float32)))
        a.salience.requires_grad_(learn)
        def forward(self,x):return attention(self,x,block)
        a.forward=types.MethodType(forward,a)
    return [l.attn.salience for l in m.layers]


def restore(ck):
    meta=ck.get('attention56',{})
    if meta.get('kind')!='weighted-dyadic' or type(meta.get('learn')) is not bool:raise ValueError('invalid metadata')
    c=Config(**ck['config']);t=UnicodeHybrid(ck['chars'],ck['merges'])
    with torch.device('meta'):m=MiniMoE(c,ck['context'])
    gates=install(m,meta['block'],meta['learn']);m.load_state_dict(ck['state'],assign=True);m.head.weight=m.emb.weight
    gates=[l.attn.salience for l in m.layers];gate_ids={id(p) for p in gates}
    opt=torch.optim.AdamW([p for p in m.parameters() if id(p) not in gate_ids],foreach=False)
    opt.add_param_group({'params':gates,'lr':.01})
    if 'optimizer' in ck:opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng'])
    return m,opt,t

@torch.inference_mode()
def assess(m,t,n):
    m.eval();out={}
    for held in (False,True):
        x,y=batch(t,n,56991,held);pred=[];loss=0.
        for a,b in chunks(x,y):
            z,_=selected(m,a,torch.tensor([n-1]));z=z[:,0];pred.extend(z.argmax(-1).tolist());loss+=F.cross_entropy(z,b,reduction='sum').item()
        out[str(held)]=dict(correct=sum(p==v for p,v in zip(pred,y.tolist())),n=len(pred),distinct=len(set(pred)),loss=loss/len(pred))
    return out


def run(path,out,expected,learn,steps):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);del ck
    gates=install(m,BLOCK,learn);opt.add_param_group({'params':gates,'lr':.01});opt.param_groups[0]['lr']=.00015
    records=[];tick=time.perf_counter()
    for i in range(steps):
        n=SCHEDULE[i%len(SCHEDULE)];x,y=batch(t,n,5656+i);m.train();opt.zero_grad(set_to_none=True);total=0.
        for a,b in chunks(x,y):
            z,aux=selected(m,a,torch.tensor([n-1]),remat=True);loss=(F.cross_entropy(z[:,0],b)+.05*aux)*len(b)/len(y);loss.backward();total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        records.append(dict(step=i+1,length=n,targets=len(y),inputs=x.numel(),loss=total));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick;out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention56=dict(kind='weighted-dyadic',block=BLOCK,learn=learn))
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train56=dict(steps=steps,seed=5656,base_sha256=expected)))
    result=dict(params=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),vocab=t.vocab,context=m.context,learn=learn,block=BLOCK,steps=steps,targets=sum(r['targets'] for r in records),inputs=sum(r['inputs'] for r in records),seconds=elapsed,records=records,gate_max=max(p.abs().max().item() for p in gates),checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'),base_sha256=expected)
    (out/'results.json').write_text(json.dumps(result,indent=2));print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha');p.add_argument('--out',type=Path);p.add_argument('--learn',action='store_true');p.add_argument('--steps',type=int,default=6,choices=range(1,49));p.add_argument('--eval',type=int,choices=(128,512,1024,2048));p.add_argument('--baseline',action='store_true');a=p.parse_args()
    if a.eval:
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True);ck=torch.load(a.checkpoint,weights_only=True,mmap=True,map_location='cpu')
        if a.baseline:
            t=UnicodeHybrid(ck['chars'],ck['merges']);m,o,c,_=migrate(ck,t,t,ck['context']);install(m,BLOCK,False)
        else:m,o,t=restore(ck)
        del ck,o;print(json.dumps(assess(m,t,a.eval)))
    else:
        if a.out is None or a.expected_sha is None:p.error('training requires --out and --expected-sha')
        run(a.checkpoint,a.out,a.expected_sha,a.learn,a.steps)
