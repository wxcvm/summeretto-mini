"""Synthetic associative recall. Targets are computed from sampled key/value maps."""
import argparse, hashlib, json, random
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE


def examples(rng, count, pairs):
    if not 1 <= pairs <= 128:
        raise ValueError('pairs must be in [1,128]')
    rows, targets, candidates = [], [], []
    for _ in range(count):
        keys = rng.sample(range(4,132), pairs)
        vals = rng.sample(range(132,260), pairs)
        j = rng.randrange(pairs)
        rows.append([v for kv in zip(keys, vals) for v in kv] + [3, keys[j]])
        targets.append(vals[j]); candidates.append(vals)
    return tuple(torch.tensor(x,dtype=torch.long) for x in (rows,targets,candidates))


@torch.inference_mode()
def evaluate(m, seed=1819, count=64):
    m.eval(); result={}
    for pairs in (4,8,16,32,64,128):
        x,y,c=examples(random.Random(seed+pairs),count,pairs)
        exact=choice=0; loss=0.
        for a,b,d in zip(x.split(8),y.split(8),c.split(8)):
            z=m(a)[0][:,-1]; loss+=float(F.cross_entropy(z,b,reduction='sum'))
            exact+=int((z.argmax(-1)==b).sum()); choice+=int((d.gather(1,z.gather(1,d).argmax(1,keepdim=True)).squeeze(1)==b).sum())
        result[str(pairs)]=dict(tokens=x.size(1),n=count,exact=exact,choice=choice,choice_chance=1/pairs,loss=loss/count)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=80,choices=range(1,301));a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(1818);rng=random.Random(1818)
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if c['config']['vocab']<260:raise ValueError('requires vocabulary >= 260')
    m=MiniMoE(Config(**c['config']),258);m.load_state_dict(c['state']);before=evaluate(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.001);n=0
    for step in range(a.steps):
        m.train();x,y,_=examples(rng,16,rng.choice((4,8,16)));z,aux,_=m(x)
        loss=F.cross_entropy(z[:,-1],y)+.05*aux;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();n+=y.numel()
    after=evaluate(m);a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/'retrieval-candidate.pt';torch.save(dict(c,context=258,state=m.state_dict(),task='synthetic_associative_recall'),dest)
    clone=MiniMoE(Config(**c['config']),258);clone.load_state_dict(torch.load(dest,weights_only=True)['state']);clone.eval();m.eval()
    with torch.no_grad():torch.testing.assert_close(clone(x)[0],m(x)[0])
    r=dict(scope='synthetic token mapping, no natural language recall or release claims',params=sum(p.numel() for p in m.parameters()),steps=a.steps,supervised_targets=n,train_pairs=[4,8,16],train_seed=1818,test_seed=1819,checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),candidate_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),reload=True,before=before,after=after)
    (a.out/'results.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if __name__=='__main__':main()
