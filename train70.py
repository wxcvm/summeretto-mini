"""Consolidate expanded vocabulary with deterministic mixed-language rehearsal."""
import argparse,json,random,sysconfig,time
from pathlib import Path
import torch
from model import UnicodeHybrid
from train64 import load
from train69 import TRAIN,HELD,SEED as EVAL_SEED
from train43 import chinese
from train57 import snippets
from train68 import update
from train51 import batch
from vocab42 import measure
from resume41 import atomic,digest
SEED=7070

def held_sets(root):
    r=random.Random(EVAL_SEED)
    return {'source':[s for k in HELD if (root/(k+'.py')).is_file() for s in r.sample(snippets((root/(k+'.py')).read_text(encoding='utf-8')),2)],'zh':r.sample(list(chinese(True)),8)}

def sample(t,pool,zh,i):
    r=random.Random(SEED+i);domain=('source','zh','source','recall')[i%4]
    if domain=='recall':
        x,y=batch(t,128,SEED+i);return domain,x,y
    text=r.choice(pool) if domain=='source' else ''.join(r.sample(zh,4))
    ids=t.encode(text,bos=True)[:257];return domain,torch.tensor([ids[:-1]]),torch.tensor([ids[1:]])

def run(path,out,expected,steps):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('checkpoint hash mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,n=load(ck);meta=ck['train64'];payload={k:ck[k] for k in ('config','context','chars','merges','attention53')};del ck
    root=Path(sysconfig.get_path('stdlib'));train=[k for k in TRAIN if (root/(k+'.py')).is_file()];pool=[s for k in train for s in snippets((root/(k+'.py')).read_text(encoding='utf-8'))];zh=list(chinese());sets=held_sets(root)
    with torch.inference_mode():before={k:measure(m,t,v) for k,v in sets.items()}
    frozen={k:p.detach().clone() for k,p in m.named_parameters() if not p.requires_grad};slots=len(opt.state);records=[];tick=time.perf_counter()
    for i in range(steps):
        domain,x,y=sample(t,pool,zh,i);loss=update(m,opt,domain,x,y);r=dict(step=i+1,domain=domain,inputs=x.numel(),targets=y.numel(),loss=loss);records.append(r);print(r,flush=True)
    elapsed=time.perf_counter()-tick;assert all(torch.equal(p,frozen[k]) for k,p in m.named_parameters() if k in frozen)
    out.mkdir(parents=True,exist_ok=True);payload['state']=m.state_dict();atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train64=meta,train70=dict(seed=SEED,steps=steps,base_sha256=expected)))
    with torch.inference_mode():after={k:measure(m,t,v) for k,v in sets.items()}
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,steps=steps,inputs=sum(r['inputs'] for r in records),targets=sum(r['targets'] for r in records),seconds=elapsed,before=before,after=after,slots_before=slots,slots_after=len(opt.state),records=records,frozen_unchanged=True,base_sha256=expected,source_hashes={k:digest(root/(k+'.py')) for k in train+list(HELD) if (root/(k+'.py')).is_file()},checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=8,choices=range(1,65));a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.steps)
