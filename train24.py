"""Arithmetic-generated Chinese comparison labels, no teacher outputs."""
import argparse,json,random,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid,batch
from budget11 import Config
from moe12 import MiniMoE
from pretrain10 import corpus
from train12 import pack,evaluate

def tasks(split):
    patterns=['{a}和{b}，较大的是？','比较{a}与{b}，输出较大数字：'] if split!='paraphrase' else ['哪一个更大：{a}、{b}？']
    return [(s.format(a=a,b=b),str(max(a,b))) for a in range(10) for b in range(10) if a!=b and ((a+b)%3==0)==(split!='train') for s in patterns]

def row(t,q,a):
    p=t.encode(q,bos=True); ids=p+t.encode(a,eos=True)
    x=torch.tensor(ids[:-1]); y=torch.tensor(ids[1:]); y[:len(p)-1]=-100
    return x,y

@torch.inference_mode()
def score(m,t,data):
    m.eval(); first=exact=0
    for q,a in data:
        p=t.encode(q,bos=True); target=t.encode(a,eos=True); got=[]
        for _ in target:
            got.append(int(m(torch.tensor([p+got]))[0][0,-1].argmax()))
            if got[-1]==2:break
        first+=int(got[0]==target[0]);exact+=int(got==target)
    return dict(n=len(data),first=first,exact=exact)

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=100);a=p.parse_args()
    torch.set_num_threads(2);c=torch.load(a.checkpoint,weights_only=True,map_location='cpu');t=UnicodeHybrid(c['chars'],c['merges']);a.out.mkdir(parents=True,exist_ok=True)
    train=[row(t,q,v) for q,v in tasks('train')]; old={k:pack(v,t) for k,v in corpus(1,80).items()};test={k:pack(v,t) for k,v in corpus(90,100).items()}
    def assess(m):return dict(task={s:score(m,t,tasks(s)) for s in ('test','paraphrase')},retention={k:v['loss'] for k,v in evaluate(m,test).items()})
    runs=[]
    for replay in (False,True):
        torch.manual_seed(2424);rng=random.Random(2424);rr=random.Random(2425);m=MiniMoE(Config(**c['config']),c['context']);m.load_state_dict(c['state']);before=assess(m);opt=torch.optim.AdamW(m.parameters(),lr=.001);targets=extra=0
        for _ in range(a.steps):
            m.train();x,y=batch([rng.choice(train) for _ in range(8)]);z,aux,_=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100)+.05*aux;targets+=int((y!=-100).sum())
            if replay:
                b=torch.stack([rr.choice(v) for v in old.values()]);z,aux,_=m(b[:,:-1]);loss=loss+.5*(F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux);extra+=b[:,1:].numel()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        after=assess(m);path=a.out/('replay.pt' if replay else 'answer_only.pt');torch.save(dict(c,state=m.state_dict()),path)
        runs.append(dict(replay=replay,steps=a.steps,targets=targets,replay_targets=extra,before=before,after=after,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    r=dict(scope='synthetic digit comparison; held-out pairs and phrasing; one seed',train_examples=len(train),params=sum(p.numel() for p in m.parameters()),base_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),runs=runs);(a.out/'results.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if __name__=='__main__':main()
