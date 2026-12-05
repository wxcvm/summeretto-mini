"""Identity-initialized depth growth and arithmetic rehearsal."""
import argparse,json,random,hashlib
from dataclasses import replace,asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid,batch
from train24 import row,score,tasks
from train25 import examples
from pretrain10 import corpus
from train12 import pack,evaluate

def grow(model,config,extra=2):
    if extra<1: raise ValueError('extra must be positive')
    c=replace(config,layers=config.layers+extra)
    new=MiniMoE(c,model.context).to(model.emb.weight)
    new.emb.load_state_dict(model.emb.state_dict());new.norm.load_state_dict(model.norm.state_dict())
    for dst,src in zip(new.layers,model.layers):dst.load_state_dict(src.state_dict())
    with torch.no_grad():
        for layer in new.layers[config.layers:]:
            layer.attn.o.weight.zero_()
            for expert in layer.moe.experts:expert.down.weight.zero_()
    return new,c

def run(path,out,steps=80):
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=True)
    ck=torch.load(path,weights_only=True,map_location='cpu');c=Config(**ck['config']);t=UnicodeHybrid(ck['chars'],ck['merges'])
    tr={k:[row(t,*v) for v in g] for k,g in examples('train').items()};test=examples('test');prior=[row(t,*v) for v in tasks('train')]
    replay={k:pack(v,t) for k,v in corpus(1,80).items()};held={k:pack(v,t) for k,v in corpus(90,100).items()}
    def assess(m):return dict(new={k:score(m,t,v) for k,v in test.items()},prior=score(m,t,tasks('test')+tasks('paraphrase')),retention={k:v['loss'] for k,v in evaluate(m,held).items()})
    results=[]
    for expanded in (False,True):
        torch.manual_seed(2626);rng=random.Random(2626);rr=random.Random(2627)
        base=MiniMoE(c,ck['context']);base.load_state_dict(ck['state']);base.eval();m,cfg=grow(base,c) if expanded else (base,c);m.eval()
        probe=torch.randint(0,c.vocab,(2,32),generator=torch.Generator().manual_seed(2628))
        with torch.no_grad():diff=(m(probe)[0]-base(probe)[0]).abs().max().item()
        assert diff<=1e-6
        before=assess(m);opt=torch.optim.AdamW(m.parameters(),lr=.0007);targets=language_targets=0
        for step in range(steps):
            m.train();samples=[rng.choice(prior) for _ in range(4)];keys=['1d_min','1d_max'] if step<steps//3 else list(tr)
            samples += [rng.choice(tr[keys[i%len(keys)]]) for i in range(4)]
            x,y=batch(samples);z,aux,_=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*aux;targets+=int((y!=-100).sum())
            b=torch.stack([rr.choice(v) for v in replay.values()]);z,aux,_=m(b[:,:-1]);loss+=.5*(F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux);language_targets+=b[:,1:].numel()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        after=assess(m);dest=out/('expanded.pt' if expanded else 'control.pt');torch.save(dict(ck,config=asdict(cfg),state=m.state_dict()),dest)
        clone=MiniMoE(cfg,ck['context']);clone.load_state_dict(torch.load(dest,weights_only=True)['state']);clone.eval();m.eval()
        with torch.no_grad():torch.testing.assert_close(clone(probe)[0],m(probe)[0])
        r=dict(expanded=expanded,config=asdict(cfg),params=sum(p.numel() for p in m.parameters()),initial_max_error=diff,steps=steps,targets=targets,replay_targets=language_targets,before=before,after=after,reload=True,sha256=hashlib.sha256(dest.read_bytes()).hexdigest());results.append(r);print(json.dumps(r),flush=True)
    result=dict(scope='one seed; reused development tests; synthetic labels; depth and extra capacity confounded; no final release holdout',base_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),runs=results)
    (out/'results.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=80,choices=range(3,301));a=p.parse_args();run(a.checkpoint,a.out,a.steps)
