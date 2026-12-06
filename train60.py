"""Sprint60: freeze non-expert parameters, repeat Sprint59 long-replay recipe."""
import argparse,json,random,sysconfig,time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate
from train53 import restore
from train50 import selected
from train51 import batch
from train54 import chunks
from train57 import snippets
from train58 import fast_recent,pairs,question,math_rows,evaluate,recall,TRAIN,HELD
from resume41 import atomic,digest
from vocab42 import measure
SEED=5959

def recipe(i,long_replay):
    if i%5==4:return 'source',0
    if i%5==3:return 'recall',2048 if long_replay and (i//5)%2 else 128
    return 'addition',1 if i%2==0 else 2

def freeze_nonexperts(m):
    for name,p in m.named_parameters():
        p.requires_grad_(".moe.experts." in name)
    return {name:p.detach().clone() for name,p in m.named_parameters() if not p.requires_grad}

def run(path,out,expected,long_replay,steps=20):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);restore(m,ck);arch=ck['attention53'];del ck;fast_recent(m,arch['blocks'])
    root=Path(sysconfig.get_path('stdlib'));rng=random.Random(SEED)
    pool=[s for k in TRAIN for s in snippets((root/(k+'.py')).read_text(encoding='utf-8'))]
    held=[s for k in HELD for s in random.Random(5859).sample(snippets((root/(k+'.py')).read_text(encoding='utf-8')),4)]
    before=evaluate(m,t);sb=measure(m,t,held);rb=recall(m,t);print('before', {k:(v['exact'],v['n']) for k,v in before.items()},sb,rb,flush=True)
    frozen=freeze_nonexperts(m)
    for g in opt.param_groups:g['lr']=.000075
    records=[];tick=time.perf_counter()
    for i in range(steps):
        m.train();opt.zero_grad(set_to_none=True);domain,n=recipe(i,long_replay)
        if domain=='recall':
            x,y=batch(t,n,SEED+i);value=0.
            for a,b in chunks(x,y):
                z,aux=selected(m,a,torch.tensor([n-1]),remat=True);loss=(F.cross_entropy(z[:,0],b)+.05*aux)*len(b)/len(y);loss.backward();value+=float(loss.detach())
            targets=y.numel();inputs=x.numel()
        else:
            if domain=='source':
                ids=t.encode(rng.choice(pool),bos=True);x=torch.tensor([ids[:-1]]);y=torch.tensor([ids[1:]])
            else:x,y=math_rows(t,[question(a,b) for a,b in rng.sample(pairs(False,n),8)])
            z,aux,_=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*aux;loss.backward();value=float(loss.detach());targets=int((y!=-100).sum());inputs=x.numel()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        r=dict(step=i+1,domain=domain,length=n,targets=targets,inputs=inputs,loss=value);records.append(r);print(r,flush=True)
    elapsed=time.perf_counter()-tick
    assert all(torch.equal(p,frozen[name]) for name,p in m.named_parameters() if name in frozen)
    out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention53=arch)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train60=dict(freeze="nonexperts",steps=steps,seed=SEED,lr=.000075,long_replay=long_replay,base_sha256=expected)))
    after=evaluate(m,t);sa=measure(m,t,held);ra=recall(m,t)
    result=dict(frozen_unchanged=True,trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=m.context,steps=steps,long_replay=long_replay,targets=sum(r['targets'] for r in records),inputs=sum(r['inputs'] for r in records),seconds=elapsed,before=before,after=after,source_before=sb,source_after=sa,recall_before=rb,recall_after=ra,records=records,base_sha256=expected,source_hashes={k:digest(root/(k+'.py')) for k in TRAIN+HELD},checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('after',{k:(v['exact'],v['n']) for k,v in after.items()},sa,ra,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=20,choices=range(5,101));p.add_argument('--long-replay',action='store_true');a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.long_replay,a.steps)
