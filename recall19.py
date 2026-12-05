"""Structured associative-recall diagnostic, not a general language model."""
import argparse, json, random
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def sample(rng, batch, pairs, keys=range(4,132)):
    rows, labels = [], []
    for _ in range(batch):
        k = rng.sample(keys,pairs); v = rng.sample(range(132,260),pairs)
        j = rng.randrange(pairs)
        rows.append([t for kv in zip(k,v) for t in kv]+[3,k[j]])
        labels.append(j)
    return torch.tensor(rows),torch.tensor(labels)


class Pointer(nn.Module):
    def __init__(self, tied=False, width=32):
        super().__init__()
        self.keys=nn.Embedding(132,width)
        self.queries=self.keys if tied else nn.Embedding(132,width)
    def forward(self, rows):
        k=self.keys(rows[:,:-2:2]); q=self.queries(rows[:,-1])
        return (k*q[:,None]).sum(-1)/k.size(-1)**.5
    def predict(self, rows):
        return rows[:,1:-2:2].gather(1,self(rows).argmax(-1,keepdim=True)).squeeze(1)


@torch.no_grad()
def evaluate(m, seed):
    result={}
    for split,keys,lengths in [('seen',range(4,100),(4,8,16,32,64,96)),('unseen',range(100,132),(4,8,16,32)),('mixed',range(4,132),(128,))]:
        for n in lengths:
            x,j=sample(random.Random(seed+n),128,n,keys)
            target=x[:,1:-2:2].gather(1,j[:,None]).squeeze(1)
            pred=m.predict(x)
            exact=x[:,1:-2:2].gather(1,(x[:,:-2:2]==x[:,-1:]).long().argmax(-1,keepdim=True)).squeeze(1)
            result[f'{split}/{n}']=dict(n=128,correct=int((pred==target).sum()),symbolic=int((exact==target).sum()))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2); results=[];a.out.mkdir(parents=True,exist_ok=True)
    for seed in (1901,1902):
        for tied in (False,True):
            torch.manual_seed(seed);rng=random.Random(seed);m=Pointer(tied);before=evaluate(m,1999)
            opt=torch.optim.AdamW(m.parameters(),lr=.02)
            for _ in range(160):
                x,j=sample(rng,32,rng.choice((4,8,16)),range(4,100));loss=F.cross_entropy(m(x),j)
                opt.zero_grad();loss.backward();opt.step()
            after=evaluate(m,1999)
            path=a.out/f'pointer-{seed}-{tied}.pt';torch.save(m.state_dict(),path)
            results.append(dict(seed=seed,tied=tied,params=sum(p.numel() for p in m.parameters()),steps=160,train_examples=5120,before=before,after=after))
    (a.out/'results.json').write_text(json.dumps(results,indent=2))
    for r in results:
        print(r['seed'],r['tied'],r['params'],{s:[sum(v['correct'] for k,v in r[stage].items() if k.startswith(s+'/')) for stage in ('before','after')] for s in ('seen','unseen','mixed')})
if __name__=='__main__':main()
