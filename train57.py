"""Vocabulary growth and mixed replay, retaining the Sprint55 attention recipe."""
import argparse,json,random,sysconfig,time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate,tokenizer_growth,chinese
from train53 import restore
from train50 import selected
from train51 import batch
from train54 import chunks
from train55 import assess
from vocab42 import measure
from resume41 import digest,atomic
TRAIN=('pickle','socket','threading','subprocess','unittest/case','email/message','http/client','logging/__init__')
HELD=('uuid','queue')
SEED=5757

def snippets(s,n=512):
    return [s[i:i+n] for i in range(0,len(s),n) if len(s[i:i+n].strip())>=32]

def run(path,out,expected,root,size):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');old=UnicodeHybrid(ck['chars'],ck['merges']);rng=random.Random(SEED)
    src=[(root/(k+'.py')).read_text(encoding='utf-8') for k in TRAIN];zh=list(chinese());new=tokenizer_growth(old,src,zh,size)
    arch=ck['attention53'];base,_,_,_=migrate(ck,old,old,ck['context']);restore(base,ck);m,opt,c,ids=migrate(ck,old,new,ck['context']);restore(m,ck)
    held=[s for k in HELD for s in rng.sample(snippets((root/(k+'.py')).read_text(encoding='utf-8')),4)]
    heldzh=rng.sample(list(chinese(True)),16);sets={'source':held,'zh':heldzh}
    base.eval();m.eval();x=torch.tensor([old.encode('return x + 2，记录',bos=True)])
    with torch.no_grad():err=(base(x)[0]-m(ids[x])[0][...,ids]).abs().max().item()
    assert err<2e-5
    baseline={k:measure(base,old,v) for k,v in sets.items()};before={k:measure(m,new,v) for k,v in sets.items()};del base,ck
    print('vocab',old.vocab,new.vocab,'before',baseline,before,flush=True)
    pool=[s for text in src for s in snippets(text)];rng.shuffle(zh);zhpool=[''.join(zh[i:i+6]) for i in range(0,len(zh),6)]
    for g in opt.param_groups:g['lr']=.00015
    records=[];tick=time.perf_counter()
    for i,domain in enumerate(('source','zh','recall','source','zh','recall','source','source')):
        m.train();opt.zero_grad(set_to_none=True)
        if domain=='recall':
            n=128 if i==2 else 512;x,y=batch(new,n,SEED+i);total=0.
            for a,b in chunks(x,y):
                z,aux=selected(m,a,torch.tensor([n-1]),remat=True);loss=(F.cross_entropy(z[:,0],b)+.05*aux)*len(b)/len(y);loss.backward();total+=float(loss.detach())
            inputs=x.numel();targets=len(y)
        else:
            text=rng.choice(pool if domain=='source' else zhpool);x=torch.tensor([new.encode(text,bos=True)]);z,aux,_=m(x[:,:-1]);y=x[:,1:];loss=F.cross_entropy(z.flatten(0,1),y.flatten())+.05*aux;loss.backward();total=float(loss.detach());inputs=targets=y.numel()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        r=dict(step=i+1,domain=domain,inputs=inputs,targets=targets,loss=total);records.append(r);print(r,flush=True)
    seconds=time.perf_counter()-tick;out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c),context=m.context,chars=new.chars,merges=new.bpe.merges,state=m.state_dict(),attention53=arch)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train57=dict(step=len(records),seed=SEED,base_sha256=expected)))
    after={k:measure(m,new,v) for k,v in sets.items()}
    result=dict(params=sum(p.numel() for p in m.parameters()),old_vocab=old.vocab,vocab=new.vocab,added_chars=new.chars[len(old.chars):],context=m.context,steps=len(records),inputs=sum(r['inputs'] for r in records),targets=sum(r['targets'] for r in records),seconds=seconds,mapped_logit_error=err,baseline=baseline,before=before,after=after,records=records,base_sha256=expected,source_hashes={k:digest(root/(k+'.py')) for k in TRAIN+HELD},checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));p.add_argument('--size',type=int,default=8192);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.stdlib,a.size)
