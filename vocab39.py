"""Vocabulary migration and matched-text continued training; no teacher labels."""
import argparse, json, math, random, sysconfig
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from tokenizer import ByteBPE, pieces
from budget11 import Config
from moe12 import MiniMoE
from pretrain10 import corpus
from scale36 import TRAIN36
from resume38 import digest, save_atomic

TRAIN39 = TRAIN36 + ('types', 'enum', 'weakref')
TEST39 = ('ipaddress', 'ast')

def extend(old, texts, size=768):
    if size < old.vocab: raise ValueError('cannot shrink')
    freq = Counter(p for s in texts for p in pieces(s) if p.isascii())
    seqs = Counter()
    for p, n in freq.items(): seqs[tuple(old.bpe.encode(p))] += n
    merges = list(old.bpe.merges)
    for new in range(old.offset, size-len(old.chars)):
        pairs = Counter()
        for s, n in seqs.items():
            for pair in zip(s,s[1:]): pairs[pair] += n
        if not pairs: break
        pair, n = min(pairs.items(),key=lambda v:(-v[1],v[0]))
        if n<2: break
        merges.append(pair); nxt=Counter()
        for s,n in seqs.items(): nxt[tuple(ByteBPE.merge(s,pair,new))]+=n
        seqs=nxt
    return UnicodeHybrid(list(old.chars),merges)

def mapping(old,new):
    if new.bpe.merges[:len(old.bpe.merges)] != old.bpe.merges or new.chars!=old.chars:
        raise ValueError('incompatible tokenizer')
    return torch.tensor(list(range(old.offset))+[new.offset+i for i in range(len(old.chars))])

def migrate(ck,old,new):
    c=replace(Config(**ck['config']),vocab=new.vocab); ids=mapping(old,new)
    w=ck['state']['emb.weight']; emb=w.new_empty((new.vocab,w.shape[1])); emb[ids]=w
    for i in range(old.offset,new.offset):
        a,b=new.bpe.merges[i-259]; emb[i]=(emb[a]+emb[b])/2
    state=dict(ck['state'], **{'emb.weight':emb,'head.weight':emb})
    with torch.device('meta'): m=MiniMoE(c,ck['context'])
    m.load_state_dict(state,assign=True);m.head.weight=m.emb.weight
    return m,c

def chunks(s): return [s[i:i+160] for i in range(0,len(s),160) if len(s[i:i+160].strip())>=20]

def prepare(root):
    import ast
    def read(names):
        data={'code':[], 'docs':[]}
        for name in names:
            s=(root/(name+'.py')).read_text(encoding='utf-8')
            data['code'].extend(chunks(s))
            for node in ast.walk(ast.parse(s)):
                if isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
                    d=ast.get_docstring(node)
                    if d:data['docs'].extend(chunks(d))
        return data
    train=read(TRAIN39); train.update({k+'-replay':v for k,v in corpus(1,80).items()})
    test=read(TEST39); test.update({k+'-replay':v for k,v in corpus(90,100).items()})
    return train,test

@torch.inference_mode()
def measure(m,t,sets):
    m.eval(); out={}
    for key, texts in sets.items():
        loss=correct=tokens=bytes_=0
        for s in texts:
            ids=t.encode(s,bos=True); assert len(ids)-1<=m.context
            x=torch.tensor([ids]); z=m(x[:,:-1])[0]; y=x[:,1:]
            loss+=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum').item();correct+=int((z.argmax(-1)==y).sum());tokens+=y.numel();bytes_+=len(s.encode('utf-8'))
        out[key]=dict(bits_per_byte=loss/math.log(2)/bytes_,tokens=tokens,bytes=bytes_,correct=correct)
    return out

def run(path,out,steps,root):
    torch.set_num_threads(2);torch.manual_seed(3939);out.mkdir(parents=True,exist_ok=True)
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');old=UnicodeHybrid(ck['chars'],ck['merges']);train,test=prepare(root)
    rng=random.Random(3939); samples=[s for group in train.values() for s in rng.sample(group,min(100,len(group)))];new=extend(old,samples)
    def valid(s): return 2<=len(old.encode(s,bos=True))<=257 and len(new.encode(s,bos=True))<=257
    train={k:[s for s in v if valid(s)] for k,v in train.items()};test={k:rng.sample([s for s in v if valid(s)],4) for k,v in test.items()}
    keys=list(train); schedule=[rng.choice(train[keys[i%len(keys)]]) for i in range(steps)]
    before_model,c=migrate(ck,old,old);before_model.eval();m,newc=migrate(ck,old,new);m.eval()
    ids=torch.tensor([old.encode('return x + 2，记录',bos=True)]);mapped=mapping(old,new)
    with torch.no_grad():
        err=(before_model(ids)[0]-m(mapped[ids])[0][...,mapped]).abs().max().item()
    assert err<2e-5
    del before_model,m
    result=dict(base_sha256=digest(path),old_vocab=old.vocab,new_vocab=new.vocab,initial_mapped_logit_max_error=err,train_modules=TRAIN39,test_modules=TEST39,source_hashes={k:digest(root/(k+'.py')) for k in TRAIN39+TEST39},license_sha256=digest(root/'LICENSE.txt'),test_texts_per_domain=4,runs=[])
    # Reload independently: assignment shares checkpoint tensors, so never reuse a mutated mapping.
    del ck
    for name,t in [('control',old),('expanded',new)]:
        ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');m,c=migrate(ck,old,t);context=ck['context'];del ck
        before=measure(m,t,test);opt=torch.optim.AdamW(m.parameters(),lr=.00015,foreach=False);tokens=bytes_=0
        for i,s in enumerate(schedule):
            m.train();b=torch.tensor([t.encode(s,bos=True)]);z,aux,_=m(b[:,:-1]);loss=F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
            tokens+=b.size(1)-1;bytes_+=len(s.encode()); print(name,i+1,float(loss.detach()),flush=True)
            del z,aux,loss
        after=measure(m,t,test);dest=out/f'{name}.pt'
        save_atomic(dest,dict(config=asdict(c),context=context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),vocab39=dict(step=steps,lr=.00015)))
        r=dict(name=name,params=sum(p.numel() for p in m.parameters()),steps=steps,targets=tokens,bytes=bytes_,before=before,after=after,checkpoint_sha256=digest(dest));result['runs'].append(r);print(json.dumps(r),flush=True)
        del m,opt
    (out/'results.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=15,choices=range(1,101));p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));a=p.parse_args();run(a.checkpoint,a.out,a.steps,a.stdlib)
