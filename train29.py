"""Decimal separator and copy curriculum ablation."""
import argparse, hashlib, json, random
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid, batch
from train24 import row, score, tasks
from train27 import fresh_pairs
from train28 import splits
from train12 import pack, evaluate
from pretrain10 import corpus


def pair_split():
    train, old = fresh_pairs()
    _, recent = splits()
    excluded = set(old+recent)
    held = [(a,b) for a in range(10,100) for b in range(a+1,100)
            if (a+b)%5==0 and (a,b) not in excluded]
    random.Random(2901).shuffle(held)
    return train, held[:32]


def numeral(n, marked):
    return ':'.join(str(n)) if marked else str(n)


def question(a,b,minimum,marked,held=False):
    a1,b1=numeral(a,marked),numeral(b,marked)
    op='较小' if minimum else '较大'
    q=f'{a1}和{b1}，{op}的是？' if held else f'比较{a1}与{b1}，输出{op}数字：'
    return q,str(min(a,b) if minimum else max(a,b))


def run(path,out,steps):
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=True)
    ck=torch.load(path,weights_only=True,map_location='cpu');cfg=Config(**ck['config']);t=UnicodeHybrid(ck['chars'],ck['merges'])
    train,held=pair_split();prior=[row(t,*item) for item in tasks('train')]
    replay={k:pack(v,t) for k,v in corpus(1,80).items()};old={k:pack(v,t) for k,v in corpus(90,100).items()}
    def assess(m,marked):
        fresh={}
        for minimum in (False,True):
            data=[question(a,b,minimum,marked,True) for x,y in held for a,b in ((x,y),(y,x))]
            fresh['min' if minimum else 'max']=score(m,t,data)
        return dict(fresh=fresh,prior=score(m,t,tasks('test')+tasks('paraphrase')),retention={k:v['loss'] for k,v in evaluate(m,old).items()})
    results=[]
    for marked in (False,True):
        torch.manual_seed(2929);rng=random.Random(2929);rr=random.Random(2930)
        m=MiniMoE(cfg,ck['context']);m.load_state_dict(ck['state']);before=assess(m,marked);opt=torch.optim.AdamW(m.parameters(),lr=.001)
        targets=0
        for step in range(steps):
            m.train();rows=[rng.choice(prior) for _ in range(4)]
            for i in range(8):
                a,b=rng.choice(train)
                if rng.randrange(2): a,b=b,a
                if step<steps//4 or i<2:
                    n=a if i%2 else b
                    rows.append(row(t,'输出数字：'+numeral(n,marked),str(n)))
                else:
                    rows.append(row(t,*question(a,b,bool(i%2),marked)))
            x,y=batch(rows);z,aux,_=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*aux;targets+=int((y!=-100).sum())
            b=torch.stack([rr.choice(v) for v in replay.values()]);z,aux,_=m(b[:,:-1]);loss+=.5*(F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        after=assess(m,marked);raw=assess(m,False) if marked else after
        dest=out/f'candidate-{marked}.pt';torch.save(dict(ck,state=m.state_dict(),digit_place_prompt=marked),dest)
        clone=MiniMoE(cfg,ck['context']);clone.load_state_dict(torch.load(dest,weights_only=True)['state']);m.eval();clone.eval()
        with torch.no_grad():torch.testing.assert_close(m(x)[0],clone(x)[0])
        r=dict(marked=marked,steps=steps,targets=targets,before=before,after=after,raw_after=raw,reload=True,sha256=hashlib.sha256(dest.read_bytes()).hexdigest());results.append(r);print(json.dumps(r),flush=True)
    data=dict(scope='synthetic; explicit colon between decimal digits; both arms share curriculum; single seed; no learned place embeddings',base_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),params=sum(p.numel() for p in m.parameters()),held_pairs=len(held),runs=results)
    (out/'results.json').write_text(json.dumps(data,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=48,choices=range(4,301));a=p.parse_args();run(a.checkpoint,a.out,a.steps)
