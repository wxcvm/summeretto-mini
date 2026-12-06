"""Grow the named-optimizer checkpoint vocabulary without resetting moments."""
import argparse,json,random,sysconfig,time
from pathlib import Path
from dataclasses import replace,asdict
import torch
from model import UnicodeHybrid
from budget11 import Config
from train64 import load
from train43 import tokenizer_growth,chinese
from train68 import update
from train57 import snippets
from vocab42 import measure
from resume41 import atomic,digest
TRAIN=('email/_encoded_words','email/_policybase','email/feedparser','email/headerregistry','email/generator','email/parser','email/policy','xml/dom/minidom','xml/sax/saxutils','xml/sax/expatreader','xmlrpc/client','xmlrpc/server','http/cookiejar','http/cookies','urllib/parse','urllib/robotparser','html/parser','html/entities','unittest/loader','unittest/result','unittest/runner','unittest/suite','unittest/util','asyncio/streams','asyncio/locks','asyncio/queues','asyncio/selector_events','asyncio/sslproto','asyncio/subprocess','multiprocessing/connection','multiprocessing/managers','multiprocessing/queues','multiprocessing/shared_memory','concurrent/futures/process','concurrent/futures/thread','importlib/_bootstrap','importlib/_bootstrap_external','importlib/resources/_common','importlib/resources/readers','zipfile/__init__','zipfile/_path/__init__','zoneinfo/_common','zoneinfo/_zoneinfo','pydoc_data/topics','turtle','tkinter/__init__','tkinter/ttk','argparse','doctest','inspect','statistics','decimal','_pydecimal','pickle','pickletools','sre_parse','sre_compile','tokenize','ast','dis','dataclasses')
HELD=('wave','aifc','netrc')
SEED=6969

def grow_rows(w,old,new):
    if new.chars[:len(old.chars)]!=old.chars or new.bpe.merges[:len(old.bpe.merges)]!=old.bpe.merges:raise ValueError('incompatible tokenizer')
    ids=torch.tensor(list(range(old.offset))+[new.offset+i for i in range(len(old.chars))]);v=w.new_empty((new.vocab,w.shape[1]));v[ids]=w
    for i in range(old.offset,new.offset):
        a,b=new.bpe.merges[i-259];v[i]=(v[a]+v[b])/2
    for ch in new.chars[len(old.chars):]:v[new.ids[ch]]=w[old.encode(ch)].mean(0)
    return v,ids

def migrate_embedding(ck,old,new):
    meta=ck['train64'];names=meta['names'];groups=ck['optimizer']['param_groups']
    if len(groups)!=1 or len(names)!=len(groups[0]['params']):raise ValueError('optimizer names mismatch')
    idx=groups[0]['params'][names.index('emb.weight')];w=ck['state']['emb.weight'];v,ids=grow_rows(w,old,new)
    state=dict(ck['optimizer']['state']);slot=dict(state[idx]);mask=torch.ones(new.vocab,dtype=torch.bool);mask[ids]=False
    for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
        if key in slot:
            if slot[key].shape!=w.shape:raise ValueError('moment shape mismatch')
            z=v.new_zeros(v.shape);z[ids]=slot[key];assert torch.equal(z[ids],slot[key]) and not z[mask].count_nonzero();slot[key]=z
    state[idx]=slot
    result=dict(ck,config=asdict(replace(Config(**ck['config']),vocab=new.vocab)),chars=new.chars,merges=new.bpe.merges,state=dict(ck['state'],**{'emb.weight':v,'head.weight':v}),optimizer=dict(ck['optimizer'],state=state));result.pop('train68',None)
    return result,ids

def run(path,out,expected,size,steps):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('checkpoint hash mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    root=Path(sysconfig.get_path('stdlib'));train=[k for k in TRAIN if (root/(k+'.py')).is_file()];held=[k for k in HELD if (root/(k+'.py')).is_file()];r=random.Random(SEED)
    texts=[(root/(k+'.py')).read_text(encoding='utf-8') for k in train];zh=list(chinese());sets={'source':[s for k in held for s in r.sample(snippets((root/(k+'.py')).read_text(encoding='utf-8')),2)],'zh':r.sample(list(chinese(True)),8)}
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');old=UnicodeHybrid(ck['chars'],ck['merges']);new=tokenizer_growth(old,texts,zh,size);print('vocab',old.vocab,new.vocab,flush=True)
    base,opt,n=load(ck);x=torch.tensor([old.encode('return x + 2，记录',bos=True)]);base.eval()
    with torch.no_grad():z=base(x)[0]
    baseline={k:measure(base,old,v) for k,v in sets.items()};del base,opt
    migrated,ids=migrate_embedding(ck,old,new);m,opt,n=load(migrated);m.eval()
    with torch.no_grad():err=(z-m(ids[x])[0][...,ids]).abs().max().item()
    assert err<2e-5
    before={k:measure(m,new,v) for k,v in sets.items()};slots=len(opt.state);payload={k:migrated[k] for k in ('config','context','chars','merges','attention53')};meta=migrated['train64'];del ck,migrated,z
    print('before',baseline,before,'error',err,flush=True)
    pool=[s for text in texts for s in snippets(text)];frozen={k:p.detach().clone() for k,p in m.named_parameters() if not p.requires_grad};records=[];tick=time.perf_counter()
    for i in range(steps):
        domain='zh' if i%3==2 else 'source';text=''.join(r.sample(zh,4)) if domain=='zh' else r.choice(pool);s=new.encode(text,bos=True)[:257];x=torch.tensor([s[:-1]]);y=torch.tensor([s[1:]]);loss=update(m,opt,domain,x,y);records.append(dict(step=i+1,domain=domain,targets=y.numel(),loss=loss));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick;assert all(torch.equal(p,frozen[k]) for k,p in m.named_parameters() if k in frozen)
    payload['state']=m.state_dict();out.mkdir(parents=True,exist_ok=True);atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train64=meta,train69=dict(seed=SEED,steps=steps,base_sha256=expected)))
    after={k:measure(m,new,v) for k,v in sets.items()};result=dict(params=sum(p.numel() for p in m.parameters()),old_vocab=old.vocab,vocab=new.vocab,added_chars=len(new.chars)-len(old.chars),steps=steps,targets=sum(r['targets'] for r in records),slots_before=slots,slots_after=len(opt.state),seconds=elapsed,mapped_logit_error=err,baseline=baseline,before=before,after=after,records=records,source_hashes={k:digest(root/(k+'.py')) for k in train+held},checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--size',type=int,default=16384);p.add_argument('--steps',type=int,default=4);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.size,a.steps)
