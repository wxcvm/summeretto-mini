"""Depth growth with name-mapped AdamW state and explicit frozen-prefix restore."""
import argparse,copy,json,random,sysconfig,time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid
from train63 import deepen,TRAIN,HELD
from train43 import chinese
from train53 import install,restore
from train58 import fast_recent,math_rows,pairs,question
from train57 import snippets
from train51 import batch
from train50 import selected
from train54 import chunks
from vocab42 import measure
from resume41 import atomic,digest

SEED=6464

def freeze_prefix(m,n):
    if type(n) is not int or not 0<=n<len(m.layers):raise ValueError('invalid frozen prefix')
    for p in m.parameters():p.requires_grad_(True)
    for layer in m.layers[:n]:layer.requires_grad_(False)

def named_trainable(m):return [(n,p) for n,p in m.named_parameters() if p.requires_grad]

def load(ck):
    meta=ck.get('train64',ck.get('train63',{}))
    n=meta.get('frozen_prefix',meta.get('old_layers'))
    if meta.get('optimizer') not in ('fresh_trainable_only','name_mapped_trainable'):raise ValueError('unsupported optimizer format')
    with torch.device('meta'):m=MiniMoE(Config(**ck['config']),ck['context'])
    m.load_state_dict(ck['state'],assign=True);m.head.weight=m.emb.weight;freeze_prefix(m,n);restore(m,ck);fast_recent(m,ck['attention53']['blocks'])
    names=named_trainable(m)
    if 'names' in meta and meta['names']!=[k for k,p in names]:raise ValueError('optimizer names mismatch')
    opt=torch.optim.AdamW([p for k,p in names],foreach=False);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng'])
    return m,opt,n

def transfer(old,opt,new):
    old_names=dict(named_trainable(old));new_names=dict(named_trainable(new));groups=opt.param_groups
    if len(groups)!=1 or set(groups[0]['params'])!=set(old_names.values()):raise ValueError('unsupported optimizer grouping')
    if not old_names.keys()<=new_names.keys():raise ValueError('missing old parameters')
    options={k:copy.deepcopy(v) for k,v in groups[0].items() if k!='params'}
    result=torch.optim.AdamW([dict(params=list(new_names.values()),**options)])
    for name,p in old_names.items():
        q=new_names[name]
        if p.shape!=q.shape:raise ValueError('shape mismatch')
        if p in opt.state:result.state[q]=copy.deepcopy(opt.state[p])
    return result

def run(path,out,expected,extra,steps):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);old,opt,n=load(ck);c=Config(**ck['config']);blocks=ck['attention53']['blocks']+[1024]*extra;del ck
    torch.manual_seed(SEED);m,c2=deepen(old,c,extra);freeze_prefix(m,n);install(m,blocks);fast_recent(m,blocks);newopt=transfer(old,opt,m)
    transferred=len(newopt.state);assert transferred==len(opt.state)
    for name,p in named_trainable(old):
        if p in opt.state:
            q=dict(named_trainable(m))[name]
            assert all(torch.equal(v,newopt.state[q][k]) for k,v in opt.state[p].items() if torch.is_tensor(v))
    old.eval();m.eval();x=torch.tensor([t.encode('return x + 2，记录',bos=True)])
    with torch.no_grad():err=(old(x)[0]-m(x)[0]).abs().max().item()
    assert err<2e-5;del old,opt
    root=Path(sysconfig.get_path('stdlib'));rng=random.Random(SEED);ev=random.Random(6363)
    held=[s for k in HELD for s in ev.sample(snippets((root/(k+'.py')).read_text(encoding='utf-8')),2)];zhheld=ev.sample(list(chinese(True)),8);sets={'source':held,'zh':zhheld}
    before={k:measure(m,t,v) for k,v in sets.items()};pool=[s for k in TRAIN for s in snippets((root/(k+'.py')).read_text(encoding='utf-8'))];zh=list(chinese());frozen={k:p.detach().clone() for k,p in m.named_parameters() if not p.requires_grad}
    for g in newopt.param_groups:g['lr']=.000075
    records=[];tick=time.perf_counter()
    for i in range(steps):
        m.train();newopt.zero_grad(set_to_none=True);domain=('source','zh','addition','recall')[i%4]
        if domain=='recall':
            length=128 if i%8==3 else 512;x,y=batch(t,length,SEED+i);value=0.
            for a,b in chunks(x,y):
                z,aux=selected(m,a,torch.tensor([length-1]),remat=True);loss=(F.cross_entropy(z[:,0],b)+.05*aux)*len(b)/len(y);loss.backward();value+=float(loss.detach())
            targets=y.numel()
        else:
            if domain=='addition':x,y=math_rows(t,[question(a,b) for a,b in rng.sample(pairs(False,1 if i%8==2 else 2),8)])
            else:
                text=rng.choice(pool) if domain=='source' else ''.join(rng.sample(zh,4));ids=t.encode(text,bos=True);x=torch.tensor([ids[:-1]]);y=torch.tensor([ids[1:]])
            z,aux,_=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*aux;loss.backward();value=float(loss.detach());targets=int((y!=-100).sum())
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);newopt.step();newopt.zero_grad(set_to_none=True)
        records.append(dict(step=i+1,domain=domain,inputs=x.numel(),targets=targets,loss=value));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick;assert all(torch.equal(p,frozen[k]) for k,p in m.named_parameters() if k in frozen)
    after={k:measure(m,t,v) for k,v in sets.items()};out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c2),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention53=dict(kind='layerwise-recent-dyadic',blocks=blocks))
    meta=dict(frozen_prefix=n,optimizer='name_mapped_trainable',names=[k for k,p in named_trainable(m)],seed=SEED,steps=steps,base_sha256=expected)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=newopt.state_dict(),rng=torch.get_rng_state(),train64=meta))
    r=dict(params=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),layers=c2.layers,vocab=t.vocab,steps=steps,inputs=sum(r['inputs'] for r in records),targets=sum(r['targets'] for r in records),seconds=elapsed,identity_error=err,transferred_slots=transferred,final_slots=len(newopt.state),frozen_unchanged=True,before=before,after=after,records=records,base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--extra',type=int,default=4);p.add_argument('--steps',type=int,default=8);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.extra,a.steps)
