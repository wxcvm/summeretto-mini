"""Verified migration and resumable mixed-domain 2048-token CPU training."""
import argparse, collections, json, random, sysconfig
from dataclasses import asdict, replace
from pathlib import Path
import torch
from budget11 import Config
from model import UnicodeHybrid
from moe12 import MiniMoE
from resume41 import atomic, digest, update, windows
from vocab42 import grow, measure

TRAIN = ('contextlib','tarfile','token','abc')
HELD = ('graphlib','reprlib')
SEED=4343
CONTEXT=2048

def chinese(held=False):
    for a in range(10,100):
        for b in range(10,100):
            if ((a+b)%5==0)!=held: continue
            yield f'计算整数加法：{a}加{b}等于{a+b}。比较数字：{a}与{b}，较大的是{max(a,b)}，较小的是{min(a,b)}。\n'

def tokenizer_growth(old,texts,zh,size):
    extra=[c for c,n in sorted(collections.Counter(c for s in zh for c in s if not c.isascii() and c not in old.ids).items(),key=lambda p:(-p[1],p[0])) if n>=2]
    if size<old.vocab:raise ValueError('cannot shrink')
    extra=extra[:size-old.vocab]
    base=grow(old,texts,size-len(extra))
    return UnicodeHybrid(list(old.chars)+extra,base.bpe.merges)

def migrate(ck,old,new,context):
    if new.chars[:len(old.chars)]!=old.chars or new.bpe.merges[:len(old.bpe.merges)]!=old.bpe.merges:raise ValueError('incompatible tokenizer')
    if len(ck['optimizer']['param_groups'])!=1:raise ValueError('unsupported optimizer grouping')
    c=replace(Config(**ck['config']),vocab=new.vocab)
    ids=torch.tensor(list(range(old.offset))+[new.offset+i for i in range(len(old.chars))]);w=ck['state']['emb.weight'];emb=w.new_empty((new.vocab,w.shape[1]));emb[ids]=w
    for i in range(old.offset,new.offset):
        a,b=new.bpe.merges[i-259];emb[i]=(emb[a]+emb[b])/2
    for ch in new.chars[len(old.chars):]:emb[new.ids[ch]]=w[old.encode(ch)].mean(0)
    with torch.device('meta'):m=MiniMoE(c,context)
    m.load_state_dict(dict(ck['state'],**{'emb.weight':emb,'head.weight':emb}),assign=True);m.head.weight=m.emb.weight
    assert next(m.parameters()) is m.emb.weight
    saved=ck['optimizer'];states=dict(saved['state']);first=saved['param_groups'][0]['params'][0];slot=dict(states[first]);mask=torch.ones(new.vocab,dtype=torch.bool);mask[ids]=False
    for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
        if key in slot:
            if slot[key].shape!=w.shape:raise ValueError('embedding moment shape')
            v=emb.new_zeros(emb.shape);v[ids]=slot[key];assert torch.equal(v[ids],slot[key]) and not v[mask].count_nonzero();slot[key]=v
    states[first]=slot;opt=torch.optim.AdamW(m.parameters(),foreach=False);opt.load_state_dict(dict(saved,state=states));torch.set_rng_state(ck['rng'])
    return m,opt,c,ids

def run(path,out,steps,root,expected,size=4096):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('checkpoint digest mismatch')
    dest=out/'resume.pt'
    if dest.exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,map_location='cpu',mmap=True);old=UnicodeHybrid(ck['chars'],ck['merges']);zh=list(chinese());rng=random.Random(SEED);rng.shuffle(zh)
    sources={k:digest(root/(k+'.py')) for k in TRAIN+HELD}
    manifest=dict(sources=sources,seed=SEED,context=CONTEXT,torch=str(torch.__version__),threads=2,python=sysconfig.get_python_version(),size=size,recipe=1)
    if 'train43' in ck:
        if ck['train43']['manifest']!=manifest:raise ValueError('manifest mismatch')
        new=old;start=ck['train43']['step']
    elif 'vocab42' in ck:
        new=tokenizer_growth(old,[(root/(k+'.py')).read_text(encoding='utf-8') for k in TRAIN],zh,size);start=0
    else:raise ValueError('unsupported checkpoint format')
    held={'code':[],'zh':random.Random(SEED+1).sample(list(chinese(True)),16)}
    for k in HELD:
        s=(root/(k+'.py')).read_text(encoding='utf-8');pool=[s[i:i+256] for i in range(0,len(s)-256,256) if s[i:i+256].strip()];held['code'].extend(rng.sample(pool,4))
    m,opt,c,ids=migrate(ck,old,new,CONTEXT);m.eval()
    with torch.device('meta'):base=MiniMoE(Config(**ck['config']),ck['context'])
    base.load_state_dict(ck['state'],assign=True);base.head.weight=base.emb.weight;base.eval();x=torch.tensor([old.encode('return x + 2，记录',bos=True)])
    with torch.no_grad():err=(base(x)[0]-m(ids[x])[0][...,ids]).abs().max().item()
    assert err<2e-5;baseline={k:measure(base,old,v) for k,v in held.items()};before={k:measure(m,new,v) for k,v in held.items()};del base,ck
    print('before',json.dumps(dict(vocab=new.vocab,baseline=baseline,before=before)),flush=True)
    code=windows(new,root,TRAIN,CONTEXT);stream=new.encode(''.join(zh),bos=True,eos=True);zrows=[torch.tensor(stream[i:i+CONTEXT+1]) for i in range(0,len(stream)-CONTEXT,CONTEXT)]
    records=[]
    for i in range(start,start+steps):
        domain='code' if i%2==0 else 'zh';r=update(m,opt,code if domain=='code' else zrows,SEED+2,i);r['domain']=domain;records.append(r);print(r,flush=True)
    after={k:measure(m,new,v) for k,v in held.items()};out.mkdir(parents=True,exist_ok=True)
    atomic(dest,dict(config=asdict(c),context=CONTEXT,chars=new.chars,merges=new.bpe.merges,state=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),train43=dict(step=start+steps,manifest=manifest)))
    result=dict(base_sha256=expected,checkpoint_sha256=digest(dest),params=sum(p.numel() for p in m.parameters()),context=CONTEXT,old_vocab=old.vocab,new_vocab=new.vocab,added_chars=new.chars[len(old.chars):],start=start,steps=steps,targets=steps*CONTEXT,mapped_logit_error=err,baseline=baseline,before=before,after=after,records=records,windows=dict(code=len(code),zh=len(zrows)),manifest=manifest)
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=2,choices=range(1,33));p.add_argument('--size',type=int,default=4096);p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));a=p.parse_args();run(a.checkpoint,a.out,a.steps,a.stdlib,a.expected_sha,a.size)
