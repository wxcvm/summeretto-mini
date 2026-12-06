"""Append BPE merges, migrate AdamW moments, and continue a verified checkpoint."""
import argparse, collections, hashlib, heapq, json, math, random, sysconfig
from dataclasses import asdict, replace
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from tokenizer import ByteBPE, pieces
from budget11 import Config
from moe12 import MiniMoE
from resume41 import digest, atomic, update, windows, TRAIN
HELD=('fractions','calendar','difflib') # earlier development modules; not a final holdout

def grow(old,texts,size):
    if size<old.vocab: raise ValueError('cannot shrink vocabulary')
    counts=collections.Counter(p for s in texts for p in pieces(s) if p.isascii())
    freq=list(counts.values()); seq=[tuple(old.bpe.encode(p)) for p in counts]
    total=collections.Counter(); index=collections.defaultdict(set)
    def adjust(i,sign):
        for p,n in collections.Counter(zip(seq[i],seq[i][1:])).items():
            total[p]+=sign*n*freq[i]
            if sign>0:index[p].add(i)
            else:index[p].discard(i)
            if total[p]>0:heapq.heappush(heap,(-total[p],p))
    heap=[]
    for i in range(len(seq)):adjust(i,1)
    merges=list(old.bpe.merges)
    for new in range(old.offset,size-len(old.chars)):
        while heap:
            neg,p=heapq.heappop(heap)
            if -neg==total[p] and -neg>=2:break
        else:break
        merges.append(p)
        for i in sorted(index[p]):
            adjust(i,-1);seq[i]=tuple(ByteBPE.merge(seq[i],p,new));adjust(i,1)
    return UnicodeHybrid(list(old.chars),merges)

def migrate(ck,old,new):
    if new.chars!=old.chars or new.bpe.merges[:len(old.bpe.merges)]!=old.bpe.merges:raise ValueError('incompatible vocabulary')
    if len(ck['optimizer']['param_groups'])!=1:raise ValueError('unsupported optimizer grouping')
    c=replace(Config(**ck['config']),vocab=new.vocab)
    ids=torch.tensor(list(range(old.offset))+[new.offset+i for i in range(len(old.chars))]);w=ck['state']['emb.weight'];emb=w.new_empty((new.vocab,w.shape[1]));emb[ids]=w
    for i in range(old.offset,new.offset):
        a,b=new.bpe.merges[i-259];emb[i]=(emb[a]+emb[b])/2
    with torch.device('meta'):m=MiniMoE(c,ck['context'])
    m.load_state_dict(dict(ck['state'],**{'emb.weight':emb,'head.weight':emb}),assign=True);m.head.weight=m.emb.weight
    assert next(m.parameters()) is m.emb.weight
    saved=ck['optimizer'];states=dict(saved['state']);first=saved['param_groups'][0]['params'][0]
    slot=dict(states[first]);mask=torch.ones(new.vocab,dtype=torch.bool);mask[ids]=False
    for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
        if key in slot:
            v=emb.new_zeros(emb.shape);v[ids]=slot[key];assert torch.equal(v[ids],slot[key]) and not v[mask].count_nonzero();slot[key]=v
    states[first]=slot;opt=torch.optim.AdamW(m.parameters(),foreach=False);opt.load_state_dict(dict(saved,state=states));torch.set_rng_state(ck['rng'])
    return m,opt,c,ids

@torch.inference_mode()
def measure(m,t,texts):
    m.eval();loss=n=bytes_=0
    for s in texts:
        x=torch.tensor([t.encode(s,bos=True)]);z=m(x[:,:-1])[0];y=x[:,1:];loss+=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum').item();n+=y.numel();bytes_+=len(s.encode())
    return dict(bpb=loss/math.log(2)/bytes_,tokens=n,bytes=bytes_)

def run(path,out,steps,size,root,expected):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('source digest mismatch')
    dest=out/'resume.pt'
    if dest.exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');old=UnicodeHybrid(ck['chars'],ck['merges'])
    texts=[(root/(k+'.py')).read_text(encoding='utf-8') for k in TRAIN];new=grow(old,texts,size);print('vocab',old.vocab,new.vocab,flush=True)
    held=[];rng=random.Random(4242)
    for name in HELD:
        s=(root/(name+'.py')).read_text(encoding='utf-8');pool=[s[i:i+256] for i in range(0,len(s)-256,256) if s[i:i+256].strip()];held.extend(rng.sample(pool,4))
    m,opt,c,ids=migrate(ck,old,new)
    with torch.device('meta'):base=MiniMoE(Config(**ck['config']),ck['context'])
    base.load_state_dict(ck['state'],assign=True);base.head.weight=base.emb.weight;base.eval();m.eval()
    x=torch.tensor([old.encode('return x + 2，记录',bos=True)])
    with torch.no_grad():err=(base(x)[0]-m(ids[x])[0][...,ids]).abs().max().item()
    assert err<2e-5;baseline=measure(base,old,held);before=measure(m,new,held);del base,ck
    data=windows(new,root,TRAIN,m.context);records=[]
    for i in range(steps):
        r=update(m,opt,data,4243,i);records.append(r);print(r,flush=True)
    after=measure(m,new,held);out.mkdir(parents=True,exist_ok=True)
    meta=dict(step=steps,seed=4243,source_hashes={k:digest(root/(k+'.py')) for k in TRAIN+HELD},base_sha256=expected)
    atomic(dest,dict(config=asdict(c),context=m.context,chars=new.chars,merges=new.bpe.merges,state=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),vocab42=meta))
    result=dict(params=sum(p.numel() for p in m.parameters()),context=m.context,old_vocab=old.vocab,new_vocab=new.vocab,steps=steps,targets=steps*m.context,mapped_logit_error=err,baseline=baseline,before=before,after=after,records=records,train_windows=len(data),checkpoint_bytes=dest.stat().st_size,checkpoint_sha256=digest(dest),metadata=meta)
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=4,choices=range(1,65));p.add_argument('--size',type=int,default=4096);p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));a=p.parse_args();run(a.checkpoint,a.out,a.steps,a.size,a.stdlib,a.expected_sha)
