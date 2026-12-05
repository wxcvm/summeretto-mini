"""Function-preserving FFN widening and synthetic arithmetic rehearsal."""
import argparse, hashlib, json, random, re
from dataclasses import asdict, replace
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid, batch
from train24 import row, score, tasks
from train25 import examples
from train12 import pack, evaluate
from pretrain10 import corpus


def widen(model, config, ffn=160):
    if ffn <= config.ffn:
        raise ValueError('FFN must grow')
    cfg = replace(config, ffn=ffn)
    new = MiniMoE(cfg, model.context).to(model.emb.weight)
    with torch.no_grad():
        for name, src in model.state_dict().items():
            dst = new.state_dict()[name]
            if dst.shape == src.shape:
                dst.copy_(src)
            elif name.endswith(('.gate.weight', '.up.weight')):
                dst[:config.ffn].copy_(src)
            elif name.endswith('.down.weight'):
                dst.zero_(); dst[:, :config.ffn].copy_(src)
            else:
                raise ValueError(name)
    return new, cfg


def fresh_pairs():
    excluded = {tuple(sorted(map(int,re.findall(r'\d+',q)))) for group in examples('test').values() for q,_ in group}
    train = [(a,b) for a in range(10,100) for b in range(a+1,100) if (a+b)%5 != 0]
    test = [(a,b) for a in range(10,100) for b in range(a+1,100) if (a+b)%5 == 0 and (a,b) not in excluded]
    random.Random(2701).shuffle(test)
    return train, test[:64]


def run(path, out, steps):
    torch.set_num_threads(2); torch.manual_seed(2727); rng=random.Random(2727)
    ck=torch.load(path,weights_only=True,map_location='cpu'); c=Config(**ck['config']); t=UnicodeHybrid(ck['chars'],ck['merges'])
    base=MiniMoE(c,ck['context']); base.load_state_dict(ck['state']); base.eval(); m,cfg=widen(base,c); m.eval()
    probe=torch.randint(0,c.vocab,(2,32)); err=(m(probe)[0]-base(probe)[0]).abs().max().item(); assert err<2e-5
    train,test=fresh_pairs(); prior=[row(t,*v) for v in tasks('train')]; old=tasks('test')+tasks('paraphrase')
    new={op:[(f'{a}和{b}，{label}的是？',str(fn(a,b))) for a,b in test] for op,label,fn in [('max','较大',max),('min','较小',min)]}
    replay={k:pack(v,t) for k,v in corpus(1,80).items()}; held={k:pack(v,t) for k,v in corpus(90,100).items()}
    def assess(model):
        return dict(prior=score(model,t,old),fresh={k:score(model,t,v) for k,v in new.items()},retention={k:v['loss'] for k,v in evaluate(model,held).items()})
    before=assess(base); print('before',before,flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=.0007); supervised=language=0
    for step in range(steps):
        m.train(); rows=[rng.choice(prior) for _ in range(4)]
        for i in range(8):
            a,b=rng.choice(train)
            if rng.randrange(2):a,b=b,a
            fn,label=(max,'较大') if i%2==0 else (min,'较小')
            rows.append(row(t,f'比较{a}与{b}，输出{label}数字：',str(fn(a,b))))
        x,y=batch(rows); z,aux,_=m(x); loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*aux; supervised+=int((y!=-100).sum())
        b=torch.stack([rng.choice(v) for v in replay.values()]); z,aux,_=m(b[:,:-1]); loss+=.5*(F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux);language+=b[:,1:].numel()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    after=assess(m); out.mkdir(parents=True,exist_ok=True); dest=out/'widened.pt';torch.save(dict(ck,config=asdict(cfg),state=m.state_dict()),dest)
    clone=MiniMoE(cfg,ck['context']);clone.load_state_dict(torch.load(dest,weights_only=True)['state']);clone.eval();m.eval()
    with torch.no_grad():torch.testing.assert_close(clone(probe)[0],m(probe)[0])
    r=dict(scope='one seed; no continued-training control; synthetic math; fresh two-digit pairs exclude Sprint 25 test pairs',base_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),config=asdict(cfg),params=sum(p.numel() for p in m.parameters()),base_params=sum(p.numel() for p in base.parameters()),initial_max_error=err,steps=steps,supervised=supervised,replay_targets=language,train_pairs=len(train),fresh_pairs=len(test),before=before,after=after,checkpoint_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),reload=True)
    (out/'results.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=80,choices=range(1,301));a=p.parse_args();run(a.checkpoint,a.out,a.steps)
