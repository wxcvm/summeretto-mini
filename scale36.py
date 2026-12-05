"""Equal-budget architecture comparison; fresh weights, not checkpoint migration."""
import argparse, json, random, sysconfig, time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid
from pretrain10 import corpus
from train12 import pack
from pretrain33 import source_data, assess, sha, TRAIN

TRAIN36=TRAIN+('operator','numbers','string')
TEST36=('configparser','shlex')

def designs(vocab):
    return {'narrow':Config(4,64,4,1,1664,vocab,8,2),
            'balanced':Config(4,256,4,1,384,vocab,8,2)}

PLAN100=Config(12,512,8,2,640,16384,8,2)

def meta_budget(c):
    with torch.device('meta'):
        m=MiniMoE(c,256)
    b=c.budget(256)
    actual=sum(p.numel() for p in m.parameters())
    assert actual==b['total_params']
    return dict(b,meta_params=actual)


def run(path,out,steps,root):
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=True)
    ck=torch.load(path,weights_only=True,map_location='cpu')
    t=UnicodeHybrid(ck['chars'],ck['merges']);del ck
    n=256; train=source_data(root,TRAIN36,t,n);test=source_data(root,TEST36,t,n)
    g=torch.Generator().manual_seed(3637)
    held={k:v[torch.randperm(len(v),generator=g)[:4]] for k,v in test.items()}
    assert all(len(v)==4 for v in held.values())
    replay={k:pack(v,t) for k,v in corpus(1,80).items()}
    old={k:pack(v,t)[:8] for k,v in corpus(90,100).items()}
    results=[]
    for name,c in designs(t.vocab).items():
        torch.manual_seed(3636);rng=random.Random(3636);m=MiniMoE(c,n)
        def evaluate(): return dict(new=assess(m,held),old=assess(m,old))
        before=evaluate();opt=torch.optim.AdamW(m.parameters(),lr=.0005);count=0;start=time.perf_counter()
        for step in range(steps):
            m.train();b=torch.stack([rng.choice(train[k]) for k in ('code','docs')]);z,aux,_=m(b[:,:-1]);loss=F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux;count+=b[:,1:].numel()
            r=torch.stack([rng.choice(v) for v in replay.values()]);z,aux,_=m(r[:,:-1]);loss+=.5*(F.cross_entropy(z.flatten(0,1),r[:,1:].reshape(-1))+.05*aux);count+=r[:,1:].numel()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        elapsed=time.perf_counter()-start;after=evaluate()
        dest=out/f'{name}.pt';torch.save(dict(config=asdict(c),context=n,chars=t.chars,merges=t.bpe.merges,state=m.state_dict()),dest)
        clone=MiniMoE(c,n);clone.load_state_dict(torch.load(dest,weights_only=True)['state']);clone.eval();m.eval()
        with torch.no_grad():torch.testing.assert_close(m(b[:,:-1])[0],clone(b[:,:-1])[0])
        result=dict(name=name,budget=meta_budget(c),steps=steps,targets=count,seconds=elapsed,before=before,after=after,reload=True,sha256=sha(dest))
        results.append(result);print(json.dumps(result),flush=True)
        del m,opt,clone
    data=dict(scope='fresh models, equal samples and updates, not compute matched; not continuation of trained weights',tokenizer_source_sha256=sha(path),context=n,train_modules=TRAIN36,test_modules=TEST36,source_hashes={k:sha(root/(k+'.py')) for k in TRAIN36+TEST36},license_sha256=sha(root/'LICENSE.txt'),runs=results,plan100=meta_budget(PLAN100))
    (out/'results.json').write_text(json.dumps(data,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=16,choices=range(1,301));p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));a=p.parse_args();run(a.checkpoint,a.out,a.steps,a.stdlib)
