"""Vocabulary growth with AdamW moment migration and 512-token training."""
import argparse,json,random,sysconfig
from collections import Counter
from dataclasses import asdict,replace
from pathlib import Path
import torch
from model import UnicodeHybrid
from budget11 import Config
from moe12 import MiniMoE
from vocab39 import extend,prepare,measure,TRAIN39
from train24 import tasks
from train25 import examples
from pretrain33 import source_data
from resume38 import digest,save_atomic

def grow(old,texts,size):
    if size<old.vocab: raise ValueError('cannot shrink')
    freq=Counter(c for s in texts for c in s if not c.isascii() and c not in old.ids)
    extra=[c for c,n in sorted(freq.items(),key=lambda x:(-x[1],x[0])) if n>=2][:size-old.vocab]
    base=extend(old,texts,size-len(extra))
    return UnicodeHybrid(old.chars+extra,base.bpe.merges)

def migrate(ck,old,new,context):
    if new.chars[:len(old.chars)]!=old.chars or new.bpe.merges[:len(old.bpe.merges)]!=old.bpe.merges:raise ValueError('incompatible tokenizer')
    ids=torch.tensor(list(range(old.offset))+[new.offset+i for i in range(len(old.chars))]);w=ck['state']['emb.weight'];emb=w.new_empty((new.vocab,w.shape[1]));emb[ids]=w
    for i in range(old.offset,new.offset):
        a,b=new.bpe.merges[i-259];emb[i]=(emb[a]+emb[b])/2
    for c in new.chars[len(old.chars):]:emb[new.ids[c]]=w[old.encode(c)].mean(0)
    cfg=replace(Config(**ck['config']),vocab=new.vocab)
    with torch.device('meta'):m=MiniMoE(cfg,context)
    m.load_state_dict(dict(ck['state'],**{'emb.weight':emb,'head.weight':emb}),assign=True);m.head.weight=m.emb.weight
    opt=torch.optim.AdamW(m.parameters(),foreach=False);saved=ck['optimizer'];states=dict(saved['state']);first=saved['param_groups'][0]['params'][0]
    assert next(m.parameters()) is m.emb.weight
    if first in states:
        slot=dict(states[first])
        for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
            if key in slot:
                assert slot[key].shape==w.shape
                v=emb.new_zeros(emb.shape);v[ids]=slot[key];slot[key]=v
        states[first]=slot
    opt.load_state_dict(dict(saved,state=states));torch.set_rng_state(ck['rng']);return m,opt,cfg,ids

def update(m,opt,b):
    m.train();z,aux,_=m(b[:,:-1]);loss=torch.nn.functional.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True);return float(loss.detach())

def run(path,out,steps,size,root):
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=True)
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');old=UnicodeHybrid(ck['chars'],ck['merges']);train,test=prepare(root)
    rng=random.Random(4040);zh=[q+a for q,a in tasks('train')]+[q+a for v in examples('train').values() for q,a in v]
    samples=[s for v in train.values() for s in rng.sample(v,min(len(v),100))]+zh;new=grow(old,samples,size);print('vocab',old.vocab,new.vocab,new.chars[len(old.chars):],flush=True)
    m,opt,cfg,ids=migrate(ck,old,new,512)
    oldmom=ck['optimizer']['state'][0]['exp_avg'];newmom=opt.state[m.emb.weight]['exp_avg'];assert torch.equal(oldmom,newmom[ids]);mask=torch.ones(new.vocab,dtype=torch.bool);mask[ids]=False;assert not newmom[mask].count_nonzero()
    held={k:rng.sample([s for s in v if len(old.encode(s,bos=True))<=257],4) for k,v in test.items()};held['zh-math']=[q+a for q,a in rng.sample(tasks('test')+tasks('paraphrase'),12)]
    with torch.device('meta'):base=MiniMoE(Config(**ck['config']),ck['context'])
    base.load_state_dict(ck['state'],assign=True);base.head.weight=base.emb.weight;base.eval();m.eval();x=torch.tensor([old.encode('比较记录 return x',bos=True)])
    with torch.no_grad():err=(base(x)[0]-m(ids[x])[0][...,ids]).abs().max().item()
    assert err<2e-5;baseline=measure(base,old,held);before=measure(m,new,held);del base,ck,oldmom,newmom
    data=source_data(root,TRAIN39,new,512);stream=new.encode('\n'.join(zh+train['zh-replay']),bos=True,eos=True);data['zh']=torch.tensor([stream[i:i+513] for i in range(0,len(stream)-512,512)])
    records=[];manifest=dict(sources={k:digest(root/(k+'.py')) for k in TRAIN39},seed=4041,context=512,torch=str(torch.__version__),threads=2)
    def payload(i):return dict(config=asdict(cfg),context=512,chars=new.chars,merges=new.bpe.merges,state=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),vocab40=dict(step=i,manifest=manifest))
    for i in range(steps):
        domain=('code','docs','zh')[i%3];b=random.Random(4041+i).choice(data[domain]).unsqueeze(0);loss=update(m,opt,b);records.append(dict(step=i+1,domain=domain,loss=loss,targets=512));print(records[-1],flush=True)
        if i+1==steps//2:
            p=out/'mid.pt';save_atomic(p,payload(i+1));del m,opt
            mid=torch.load(p,weights_only=True,map_location='cpu',mmap=True);assert mid['vocab40']['manifest']==manifest;m,opt,cfg,_=migrate(mid,new,new,512);del mid;print('midpoint reloaded',flush=True)
    after=measure(m,new,held);dest=out/'candidate.pt';save_atomic(dest,payload(steps))
    result=dict(base_sha256=digest(path),checkpoint_sha256=digest(dest),old_vocab=old.vocab,new_vocab=new.vocab,added_chars=new.chars[len(old.chars):],params=sum(p.numel() for p in m.parameters()),context=512,steps=steps,targets=steps*512,initial_mapped_logit_max_error=err,moments_preserved=True,midpoint_reloaded=True,baseline=baseline,before=before,after=after,records=records,manifest=manifest)
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=6,choices=range(2,33));p.add_argument('--size',type=int,default=1024);p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));a=p.parse_args();run(a.checkpoint,a.out,a.steps,a.size,a.stdlib)
