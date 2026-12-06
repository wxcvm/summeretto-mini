"""Recall curriculum using last-position logits; no claim of semantic long context."""
import argparse, json, random, sysconfig
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate
from resume41 import digest, atomic
from vocab42 import measure

CONTEXT=8192
SEED=4545

def example(t,length,label,seed,held=False):
    rng=random.Random(seed)
    digit=t.encode(str(label))
    if len(digit)!=1: raise ValueError('single digit required')
    prefix=t.encode('记录编号：'+str(label)+'。' if held else '记录密码：'+str(label)+'。',bos=True)
    suffix=t.encode('编号：' if held else '密码：')
    filler=t.encode('无关文字。普通记录。' if held else '无关记录。其他文字。')
    k=length-len(prefix)-len(suffix)
    if k<0 or not filler:raise ValueError('invalid length')
    shift=rng.randrange(len(filler)); filler=filler[shift:]+filler[:shift]
    return prefix+(filler*((k+len(filler)-1)//len(filler)))[:k]+suffix,digit[0]

def last(m,ids):
    if ids.ndim!=2 or not 0<ids.shape[1]<=m.context:raise ValueError('invalid context')
    x=m.emb(ids);aux=[]
    for layer in m.layers:
        x,a,_=layer(x);aux.append(a)
    return m.head(m.norm(x[:,-1])),torch.stack(aux).mean()

@torch.inference_mode()
def assess(m,t):
    m.eval();digits=torch.tensor([t.encode(str(i))[0] for i in range(10)]);out={}
    for n in (128,1024,8192):
        for held in (False,True):
            correct=restricted=0; preds=[]
            for i in (0,3,6,9):
                x,y=example(t,n,i,4550+i,held);z,_=last(m,torch.tensor([x]));p=int(z.argmax(-1));q=int(digits[z[:,digits].argmax(-1)])
                correct+=p==y;restricted+=q==y;preds.append(q)
            out[f'{n}/{held}']=dict(n=4,free=correct,digit_only=restricted,distinct_digit_predictions=len(set(preds)))
    return out

def run(path,out,expected,root):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('checkpoint digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,CONTEXT);del ck
    held=[(root/(k+'.py')).read_text(encoding='utf-8')[:1024] for k in ('gzip','bz2')];held=[s[i:i+256] for s in held for i in range(0,len(s),256)]
    before=assess(m,t);old=measure(m,t,held);print('before',json.dumps(before),old,flush=True)
    records=[];rng=random.Random(SEED)
    for step in range(12):
        n=128 if step<8 else 1024 if step<11 else 8192
        labels=rng.sample(range(10),4 if step<11 else 1)
        rows=[example(t,n,i,SEED+step*10+i) for i in labels];x=torch.tensor([a for a,b in rows]);y=torch.tensor([b for a,b in rows]);m.train();z,aux=last(m,x);loss=F.cross_entropy(z,y)+.05*aux
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        r=dict(step=step+1,context=n,supervised_targets=len(labels),input_tokens=x.numel(),loss=float(loss.detach()));records.append(r);print(r,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c),context=CONTEXT,chars=t.chars,merges=t.bpe.merges,state=m.state_dict());atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train45=dict(step=len(records),seed=SEED)))
    after=assess(m,t);new=measure(m,t,held)
    result=dict(base_sha256=expected,params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=CONTEXT,steps=len(records),supervised_targets=sum(r['supervised_targets'] for r in records),input_tokens=sum(r['input_tokens'] for r in records),before=before,after=after,source_before=old,source_after=new,records=records,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print('after',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.stdlib)
