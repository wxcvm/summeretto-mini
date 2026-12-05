"""Controlled small MoE router experiment; synthetic data, not 10B training."""
import argparse, json, random, math
from pathlib import Path
from dataclasses import asdict
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from pretrain10 import corpus
from model import UnicodeHybrid


def pack(docs,t,n=48):
    ids=[v for s in docs for v in t.encode(s,bos=True,eos=True)]
    return torch.tensor([ids[i:i+n+1] for i in range(0,len(ids)-n,n)])

@torch.no_grad()
def evaluate(m,data):
    m.eval(); result={}
    for key,seq in data.items():
        losses=0.; tokens=0; loads=[]
        for b in seq.split(8):
            z,_,l=m(b[:,:-1]); y=b[:,1:]
            losses+=float(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));tokens+=y.numel()
            loads.append(l*len(b))
        load=torch.stack(loads).sum(0)/len(seq)
        cv=(load.std(dim=-1,unbiased=False)/load.mean(dim=-1)).mean().item()
        result[key]=dict(loss=losses/tokens,tokens=tokens,load=load.tolist(),mean_load_cv=cv)
    return result


def run(c,t,train,test,steps,coef,out):
    torch.manual_seed(1212); rng=random.Random(1212)
    m=MiniMoE(c,48); opt=torch.optim.AdamW(m.parameters(),lr=.001)
    before=evaluate(m,test); initial=m.layers[0].moe.router.weight.detach().clone(); n=0
    for _ in range(steps):
        m.train(); b=torch.stack([train[k][rng.randrange(len(train[k]))] for k in train for _ in range(2)])
        z,aux,_=m(b[:,:-1]); y=b[:,1:]
        loss=F.cross_entropy(z.flatten(0,1),y.flatten())+coef*aux
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();n+=y.numel()
    after=evaluate(m,test); changed=not torch.equal(initial,m.layers[0].moe.router.weight)
    path=out/f'moe_aux_{coef}.pt';torch.save(dict(config=asdict(c),context=48,chars=t.chars,merges=t.bpe.merges,state=m.state_dict()),path)
    clone=MiniMoE(c,48);clone.load_state_dict(torch.load(path,weights_only=True)['state']); clone.eval();m.eval()
    with torch.no_grad():torch.testing.assert_close(clone(b[:,:-1])[0],m(b[:,:-1])[0])
    return dict(aux_coef=coef,steps=steps,target_tokens=n,router_changed=changed,reload=True,before=before,after=after)


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=40,choices=range(1,101));p.add_argument('--out',type=Path,default=Path('outputs/sprint12'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    tr,te=corpus(1,80),corpus(90,100)
    assert not {s for v in tr.values() for s in v}&{s for v in te.values() for s in v}
    chars=sorted({c for v in tr.values() for s in v for c in s if not c.isascii()});t=UnicodeHybrid(chars,[])
    c=Config(2,64,4,1,48,t.vocab,8,2)
    train,test=({k:pack(v,t) for k,v in d.items()} for d in (tr,te))
    r=dict(scope='fresh small MoE, synthetic same-template held-out numbers, single seed',config=asdict(c),context=48,budget=c.budget(48),train_docs=sum(map(len,tr.values())),test_docs=sum(map(len,te.values())),runs=[run(c,t,train,test,a.steps,k,a.out) for k in (0.,.05)])
    (a.out/'results.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in r.items() if k!='runs'}));print([(s['aux_coef'],s['target_tokens'],{k:(round(v['loss'],4),round(v['mean_load_cv'],4)) for k,v in s['after'].items()}) for s in r['runs']])
if __name__=='__main__':main()
