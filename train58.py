"""Mixed source/answer-only training and unrestricted arithmetic generation evaluation."""
import argparse, collections, json, random, sysconfig, time, types
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from moe12 import Attention
from train43 import migrate
from train53 import restore
from train50 import selected
from train51 import batch
from train54 import chunks
from train57 import snippets
from resume41 import atomic, digest
from vocab42 import measure

TRAIN=('base64','json/decoder','hashlib','csv')
HELD=('shutil','tempfile')
SEED=5858

def fast_recent(m,blocks):
    # Recent-dyadic attention has no compressed history in the first two blocks.
    for layer,b in zip(m.layers,blocks):
        a=layer.attn; original=a.forward
        def forward(self,x,b=b,fn=original):
            return Attention.forward(self,x) if x.shape[1]<=2*b else fn(x)
        a.forward=types.MethodType(forward,a)

def pairs(held,digits):
    lo,hi=(0,10) if digits==1 else (10,100)
    return [(a,b) for a in range(lo,hi) for b in range(a,hi) if ((a*17+b*7)%5==0)==held]

def question(a,b,alternate=False):
    return (f'{a}与{b}相加等于多少？答案：' if alternate else f'计算：{a}+{b}='), str(a+b)

def math_rows(t,examples):
    seq=[]
    for q,a in examples:
        p=t.encode(q,bos=True); target=t.encode(a,eos=True); full=p+target
        seq.append((full[:-1],[-100]*(len(p)-1)+target))
    n=max(len(x) for x,y in seq)
    x=torch.zeros(len(seq),n,dtype=torch.long);y=torch.full_like(x,-100)
    for i,(a,b) in enumerate(seq):x[i,:len(a)]=torch.tensor(a);y[i,:len(b)]=torch.tensor(b)
    return x,y

def evaluation_cases():
    r=random.Random(58991);out={}
    for d in (1,2):
        p=pairs(True,d); sample=r.sample(p,min(12,len(p)))
        for alt in (False,True):out[f'{d}/{alt}']=[question(a,b,alt) for a,b in sample]
    return out

@torch.inference_mode()
def evaluate(m,t):
    m.eval();out={}
    for name,cases in evaluation_cases().items():
        groups=collections.defaultdict(list);pred=[None]*len(cases)
        for i,(q,a) in enumerate(cases):
            p=t.encode(q,bos=True);groups[len(p)].append((i,p))
        for group in groups.values():
            x=torch.tensor([p for _,p in group]);generated=[[] for _ in group];finished=[False]*len(group)
            for _ in range(4):
                z,_=selected(m,x,torch.tensor([x.size(1)-1]));v=z[:,0].argmax(-1)
                for j,k in enumerate(v.tolist()):
                    if not finished[j]:generated[j].append(k);finished[j]=k==2
                x=torch.cat((x,v[:,None]),1)
                if all(finished):break
            for (i,_),g in zip(group,generated):pred[i]=g
        gold=[t.encode(a,eos=True) for q,a in cases]
        out[name]=dict(n=len(gold),exact=sum(a==b for a,b in zip(pred,gold)),first=sum(a[0]==b[0] for a,b in zip(pred,gold)),examples=[dict(prompt=q,expected=a,prediction=t.decode(p,errors='replace'),eos=2 in p) for (q,a),p in zip(cases,pred)])
    return out

@torch.inference_mode()
def recall(m,t):
    m.eval();out={}
    for n in (128,512,2048):
        ok=0
        for alt in (False,True):
            x,y=batch(t,n,58992,alt)
            for a,b in chunks(x,y):
                z,_=selected(m,a,torch.tensor([n-1]));ok+=int((z[:,0].argmax(-1)==b).sum())
        out[str(n)]=dict(correct=ok,n=20)
    return out

def run(path,out,expected,steps=40,lr=.0003):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);restore(m,ck);arch=ck['attention53'];del ck;fast_recent(m,arch['blocks'])
    root=Path(sysconfig.get_path('stdlib'));rng=random.Random(SEED)
    pool=[s for k in TRAIN for s in snippets((root/(k+'.py')).read_text(encoding='utf-8'))]
    held=[s for k in HELD for s in random.Random(SEED+1).sample(snippets((root/(k+'.py')).read_text(encoding='utf-8')),4)]
    before=evaluate(m,t);sb=measure(m,t,held);rb=recall(m,t);print('before', {k:(v['exact'],v['n']) for k,v in before.items()},sb,rb,flush=True)
    for g in opt.param_groups:g['lr']=lr
    records=[];tick=time.perf_counter()
    for i in range(steps):
        m.train();opt.zero_grad(set_to_none=True)
        if i%5==4:
            domain='source';ids=t.encode(rng.choice(pool),bos=True);x=torch.tensor([ids[:-1]]);y=torch.tensor([ids[1:]]);z,a,_=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten())+.05*a;loss.backward();targets=y.numel();inputs=x.numel();value=float(loss.detach())
        elif i%10==3:
            domain='recall';x,y=batch(t,128 if i<20 else 512,SEED+i);value=0.
            for aa,bb in chunks(x,y):
                z,a=selected(m,aa,torch.tensor([aa.shape[1]-1]));loss=(F.cross_entropy(z[:,0],bb)+.05*a)*len(bb)/len(y);loss.backward();value+=float(loss.detach())
            targets=y.numel();inputs=x.numel()
        else:
            domain='addition';d=1 if i%2==0 else 2;ex=[question(a,b) for a,b in rng.sample(pairs(False,d),8)];x,y=math_rows(t,ex);z,a,_=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*a;loss.backward();targets=int((y!=-100).sum());inputs=x.numel();value=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        records.append(dict(step=i+1,domain=domain,targets=targets,inputs=inputs,loss=value));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick;out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention53=arch)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train58=dict(steps=steps,seed=SEED,lr=lr,base_sha256=expected)))
    after=evaluate(m,t);sa=measure(m,t,held);ra=recall(m,t)
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,steps=steps,lr=lr,targets=sum(r['targets'] for r in records),inputs=sum(r['inputs'] for r in records),seconds=elapsed,before=before,after=after,source_before=sb,source_after=sa,recall_before=rb,recall_after=ra,records=records,base_sha256=expected,source_hashes={k:digest(root/(k+'.py')) for k in TRAIN+HELD},checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('after', {k:(v['exact'],v['n']) for k,v in after.items()},sa,ra,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=40,choices=range(1,101));p.add_argument('--lr',type=float,default=.0003);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.steps,a.lr)
