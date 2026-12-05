"""Explicit answer-length hints; constrained diagnostics are not free generation."""
import argparse, hashlib, json, random, re
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid, batch
from train24 import row, tasks
from train25 import examples
from train27 import fresh_pairs
from train28 import splits
from train29 import pair_split as split29
from train30 import pair_split as split30, question
from train31 import diagnostic, weighted_loss
from train12 import pack, evaluate
from pretrain10 import corpus


def split():
    train, old = fresh_pairs()
    excluded = set(old + splits()[1] + split29()[1] + split30()[1])
    excluded |= {tuple(sorted(map(int,re.findall(r'\d+',q)))) for g in examples('test').values() for q,_ in g}
    held = [(a,b) for a in range(10,100) for b in range(a+1,100) if (a+b)%5==0 and (a,b) not in excluded]
    random.Random(3201).shuffle(held)
    return train, held[:16]


def hint(q, enabled):
    return '2|'+q if enabled else q


@torch.inference_mode()
def digits_only(m,t,data):
    """Exactly two digit tokens; also test second digit given the true first."""
    m.eval(); digits=[t.encode(str(i)) for i in range(10)]
    if any(len(d)!=1 for d in digits): raise ValueError('single digit tokens required')
    allowed=torch.tensor([d[0] for d in digits]); groups={}
    for q,a in data:
        x=t.encode(q,bos=True); y=t.encode(a)
        if len(y)!=2 or any(v not in allowed.tolist() for v in y): raise ValueError('two-digit target required')
        groups.setdefault(len(x),[]).append((x,y))
    out=dict(n=len(data),exact=0,first=0,second_given_first=0)
    for items in groups.values():
        for i in range(0,len(items),16):
            x,y=(torch.tensor(v) for v in zip(*items[i:i+16]))
            first=allowed[m(x)[0][:,-1,allowed].argmax(-1)]
            seq=torch.cat((torch.cat((x,first[:,None]),1),torch.cat((x,y[:,:1]),1)),0)
            second,teacher=allowed[m(seq)[0][:,-1,allowed].argmax(-1)].chunk(2)
            out['first']+=int((first==y[:,0]).sum());out['exact']+=int(((first==y[:,0])&(second==y[:,1])).sum());out['second_given_first']+=int((teacher==y[:,1]).sum())
    return out


def run(path,out,steps):
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=True)
    ck=torch.load(path,map_location='cpu',weights_only=True);cfg=Config(**ck['config']);t=UnicodeHybrid(ck['chars'],ck['merges'])
    train,held=split();prior=[row(t,*v) for v in tasks('train')];replay={k:pack(v,t) for k,v in corpus(1,80).items()};old={k:pack(v,t) for k,v in corpus(90,100).items()}
    def assess(m,enabled):
        data=[(hint(q,enabled),a) for x,y in held for u,v in ((x,y),(y,x)) for minimum in (False,True) for q,a in [question(u,v,minimum,False,True)]]
        return dict(free=diagnostic(m,t,data),digit_only=digits_only(m,t,data),prior=diagnostic(m,t,tasks('test')+tasks('paraphrase')),retention={k:v['loss'] for k,v in evaluate(m,old).items()})
    runs=[]
    for enabled in (False,True):
        torch.manual_seed(3232);rng=random.Random(3232);rr=random.Random(3233);m=MiniMoE(cfg,ck['context']);m.load_state_dict(ck['state']);before=assess(m,enabled);print('before',enabled,before,flush=True)
        opt=torch.optim.AdamW(m.parameters(),lr=.0005);targets=language=0
        for step in range(steps):
            m.train();rows=[rng.choice(prior) for _ in range(4)]
            for i in range(8):
                a,b=rng.choice(train)
                if rng.randrange(2):a,b=b,a
                q,v=('输出数字：'+str(a),str(a)) if i<2 else question(a,b,bool(i%2),False)
                rows.append(row(t,hint(q,enabled),v))
            x,y=batch(rows);z,aux,_=m(x);loss=weighted_loss(z,y,.5)+.05*aux;targets+=int((y!=-100).sum())
            b=torch.stack([rr.choice(v) for v in replay.values()]);z,aux,_=m(b[:,:-1]);loss+=.5*(F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux);language+=b[:,1:].numel()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        after=assess(m,enabled);raw=assess(m,False) if enabled else after
        dest=out/f'candidate-{enabled}.pt';torch.save(dict(ck,state=m.state_dict(),length_hint=enabled),dest)
        clone=MiniMoE(cfg,ck['context']);clone.load_state_dict(torch.load(dest,weights_only=True)['state']);m.eval();clone.eval()
        with torch.no_grad():torch.testing.assert_close(m(x)[0],clone(x)[0])
        r=dict(hint=enabled,steps=steps,targets=targets,replay_targets=language,before=before,after=after,raw_after=raw,reload=True,sha256=hashlib.sha256(dest.read_bytes()).hexdigest());runs.append(r);print('after',enabled,r,flush=True)
    result=dict(scope='synthetic; 16 fresh unordered pairs; two orders and operators; oracle-length digit-only diagnostic not free generation; single seed',params=sum(p.numel() for p in m.parameters()),base_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),held_pairs=len(held),runs=runs)
    (out/'results.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=16,choices=range(1,301));a=p.parse_args();run(a.checkpoint,a.out,a.steps)
