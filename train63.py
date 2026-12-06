"""Grow vocabulary and append identity-initialized MoE blocks; fresh optimizer."""
import argparse,json,random,sysconfig,time
from pathlib import Path
from dataclasses import asdict,replace
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from budget11 import Config
from moe12 import MiniMoE
from train43 import migrate,tokenizer_growth,chinese
from train53 import install,restore
from train58 import fast_recent,recall,evaluate,math_rows,pairs,question
from train57 import snippets
from vocab42 import measure
from resume41 import atomic,digest
TRAIN=('ast','dis','typing','inspect','pydoc','asyncio/base_events','asyncio/tasks','multiprocessing/pool','email/_header_value_parser','decimal','_pydecimal','pathlib/__init__','importlib/metadata/__init__','unittest/mock','doctest','urllib/request','http/server','xml/etree/ElementTree')
HELD=('secrets','ipaddress')
SEED=6363

def deepen(m,c,extra):
    if extra<1:raise ValueError('extra must be positive')
    new=replace(c,layers=c.layers+extra);g=MiniMoE(new,m.context)
    missing,unexpected=g.load_state_dict(m.state_dict(),strict=False)
    if unexpected or any(not k.startswith(tuple(f'layers.{i}.' for i in range(c.layers,new.layers))) for k in missing):raise ValueError('unexpected migration')
    with torch.no_grad():
        for layer in g.layers[c.layers:]:
            layer.attn.o.weight.zero_()
            for e in layer.moe.experts:e.down.weight.zero_()
    return g,new

def run(path,out,expected,size,extra,steps):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(SEED)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    root=Path(sysconfig.get_path('stdlib'));rng=random.Random(SEED)
    src=[(root/(k+'.py')).read_text(encoding='utf-8') for k in TRAIN];zh=list(chinese())
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');old=UnicodeHybrid(ck['chars'],ck['merges']);new=tokenizer_growth(old,src,zh,size);print('vocab',old.vocab,new.vocab,flush=True)
    base,_,_,_=migrate(ck,old,old,ck['context']);restore(base,ck);fast_recent(base,ck['attention53']['blocks'])
    m,_,c,ids=migrate(ck,old,new,ck['context']);g,c2=deepen(m,c,extra);blocks=ck['attention53']['blocks']+[1024]*extra;install(g,blocks);fast_recent(g,blocks);del m,ck
    x=torch.tensor([old.encode('return x + 2，记录',bos=True)]);base.eval();g.eval()
    with torch.no_grad():err=(base(x)[0]-g(ids[x])[0][...,ids]).abs().max().item()
    assert err<2e-5
    held=[s for k in HELD for s in rng.sample(snippets((root/(k+'.py')).read_text(encoding='utf-8')),2)];zhheld=rng.sample(list(chinese(True)),8);sets={'source':held,'zh':zhheld}
    baseline={k:measure(base,old,v) for k,v in sets.items()};before={k:measure(g,new,v) for k,v in sets.items()};del base
    print('before',baseline,before,'mapped error',err,flush=True)
    # Freeze the inherited blocks; train appended blocks and the tied embedding/output.
    for layer in g.layers[:c.layers]:layer.requires_grad_(False)
    frozen={n:p.detach().clone() for n,p in g.named_parameters() if not p.requires_grad}
    opt=torch.optim.AdamW([p for p in g.parameters() if p.requires_grad],lr=.00015,foreach=False)
    pool=[s for text in src for s in snippets(text)];records=[];tick=time.perf_counter()
    for i in range(steps):
        g.train();opt.zero_grad(set_to_none=True)
        if i%4==3:
            x,y=math_rows(new,[question(a,b) for a,b in rng.sample(pairs(False,1 if i%8==3 else 2),8)]);domain='addition'
        else:
            text=rng.choice(pool) if i%4!=2 else ''.join(rng.sample(zh,4));domain='source' if i%4!=2 else 'zh';s=new.encode(text,bos=True);x=torch.tensor([s[:-1]]);y=torch.tensor([s[1:]])
        z,a,_=g(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*a;loss.backward();torch.nn.utils.clip_grad_norm_(g.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        records.append(dict(step=i+1,domain=domain,inputs=x.numel(),targets=int((y!=-100).sum()),loss=float(loss.detach())));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick;assert all(torch.equal(p,frozen[n]) for n,p in g.named_parameters() if n in frozen)
    out.mkdir(parents=True,exist_ok=True);payload=dict(config=asdict(c2),context=g.context,chars=new.chars,merges=new.bpe.merges,state=g.state_dict(),attention53=dict(kind='layerwise-recent-dyadic',blocks=blocks))
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train63=dict(seed=SEED,steps=steps,old_layers=c.layers,freeze='old_blocks',optimizer='fresh_trainable_only',base_sha256=expected)))
    after={k:measure(g,new,v) for k,v in sets.items()}
    result=dict(params=sum(p.numel() for p in g.parameters()),trainable=sum(p.numel() for p in g.parameters() if p.requires_grad),old_vocab=old.vocab,vocab=new.vocab,added_chars=len(new.chars)-len(old.chars),layers=c2.layers,steps=steps,inputs=sum(r['inputs'] for r in records),targets=sum(r['targets'] for r in records),seconds=elapsed,mapped_logit_error=err,baseline=baseline,before=before,after=after,records=records,frozen_unchanged=True,source_hashes={k:digest(root/(k+'.py')) for k in TRAIN+HELD},base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--size',type=int,default=16384);p.add_argument('--extra',type=int,default=4);p.add_argument('--steps',type=int,default=8);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.size,a.extra,a.steps)
