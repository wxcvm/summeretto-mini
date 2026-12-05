"""Replay-weight ablation using programmatically computed min/max targets."""
import argparse, hashlib, json, random
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from model import UnicodeHybrid, batch
from moe12 import MiniMoE
from pretrain10 import corpus
from train12 import pack, evaluate
from train24 import row, score, tasks


def examples(split):
    rng=random.Random(2500 if split=='train' else 2501)
    out={}
    for digits in (1,2):
        nums=range(10) if digits==1 else range(10,100)
        pairs=[(a,b) for a in nums for b in nums if a<b and ((a+b)%5==0)==(split!='train')]
        rng.shuffle(pairs)
        for op in ('min','max'):
            name='较小' if op=='min' else '较大'
            data=[]
            for a,b in pairs[:(len(pairs) if split=='train' and digits==1 else 160 if split=='train' else 32)]:
                if rng.randrange(2):a,b=b,a
                q=f'比较{a}与{b}，输出{name}数字：' if split=='train' else f'{a}和{b}，{name}的是？'
                data.append((q,str((min if op=='min' else max)(a,b))))
            out[f'{digits}d_{op}']=data
    return out


def run(checkpoint,out,steps):
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=True)
    c=torch.load(checkpoint,weights_only=True,map_location='cpu');t=UnicodeHybrid(c['chars'],c['merges'])
    train=examples('train');test=examples('test');tr={k:[row(t,*v) for v in group] for k,group in train.items()}
    old={k:pack(v,t) for k,v in corpus(1,80).items()};hold={k:pack(v,t) for k,v in corpus(90,100).items()}
    def assess(m):
        return dict(task={k:score(m,t,v) for k,v in test.items()},previous=score(m,t,tasks('test')+tasks('paraphrase')),retention={k:v['loss'] for k,v in evaluate(m,hold).items()})
    runs=[]
    for seed in (2501,2502):
        for weight in (.15,.5):
            torch.manual_seed(seed);rng=random.Random(seed);rr=random.Random(seed+100)
            m=MiniMoE(Config(**c['config']),c['context']);m.load_state_dict(c['state']);before=assess(m) if not runs else runs[0]['before'];opt=torch.optim.AdamW(m.parameters(),lr=.0007)
            targets=extra=0
            for _ in range(steps):
                m.train();x,y=batch([rng.choice(v) for v in tr.values() for _ in range(2)]);z,aux,_=m(x)
                loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*aux;targets+=int((y!=-100).sum())
                b=torch.stack([rr.choice(v) for v in old.values()]);z,aux,_=m(b[:,:-1]);loss+=weight*(F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux);extra+=b[:,1:].numel()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            after=assess(m);path=out/f'candidate-{seed}-{weight}.pt';torch.save(dict(c,state=m.state_dict()),path)
            clone=MiniMoE(Config(**c['config']),c['context']);clone.load_state_dict(torch.load(path,weights_only=True)['state']);clone.eval();m.eval()
            with torch.no_grad():torch.testing.assert_close(clone(x)[0],m(x)[0])
            runs.append(dict(seed=seed,replay_weight=weight,steps=steps,targets=targets,replay_targets=extra,before=before,after=after,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),reload=True))
            print(seed,weight,after,flush=True)
    result=dict(scope='synthetic min/max; disjoint unordered pairs between Sprint25 train and test; different templates; prior checkpoint may have seen single-digit pairs',base_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),train_counts={k:len(v) for k,v in train.items()},test_counts={k:len(v) for k,v in test.items()},params=sum(p.numel() for p in m.parameters()),runs=runs)
    (out/'results.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=100,choices=range(1,301));a=p.parse_args();run(a.checkpoint,a.out,a.steps)
