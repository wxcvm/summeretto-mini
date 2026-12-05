"""Continue 10M candidate with numeric rehearsal and EOS diagnostics."""
import argparse, hashlib, json, random
from collections import defaultdict
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid, batch
from train24 import row, tasks
from train30 import pair_split, question, numeral
from pretrain10 import corpus
from train12 import pack, evaluate


def weighted_loss(logits, labels, eos_weight=.5):
    if not 0 < eos_weight <= 1:
        raise ValueError('EOS weight must be in (0,1]')
    active = labels != -100
    weights = torch.where(labels == 2, eos_weight, 1.) * active
    if not active.any():
        raise ValueError('no supervised labels')
    losses = F.cross_entropy(logits.flatten(0,1), labels.flatten(), ignore_index=-100, reduction='none').reshape_as(labels)
    return (losses * weights).sum() / weights.sum()


@torch.inference_mode()
def diagnostic(m,t,data):
    m.eval(); groups=defaultdict(list)
    for q,a in data:
        p=t.encode(q,bos=True); y=t.encode(a,eos=True)
        groups[(len(p),len(y))].append((p,y))
    result=dict(n=len(data),exact=0,first=0,premature_eos=0,answer_without_eos=0)
    for (_,n),items in groups.items():
        for start in range(0,len(items),16):
            block=items[start:start+16]; p=torch.tensor([x for x,_ in block]); y=torch.tensor([a for _,a in block]); seq=p
            for _ in range(n):
                next_id=m(seq)[0][:,-1].argmax(-1,keepdim=True);seq=torch.cat((seq,next_id),1)
            got=seq[:,-n:]; result['exact']+=int((got==y).all(1).sum());result['first']+=int((got[:,0]==y[:,0]).sum())
            result['premature_eos']+=int((got[:,:-1]==2).any(1).sum());result['answer_without_eos']+=int(((got[:,:-1]==y[:,:-1]).all(1)&(got[:,-1]!=2)).sum())
    return result


def run(path,out,steps,seed=3131,eos_weight=.5):
    torch.set_num_threads(2);torch.manual_seed(seed);rng=random.Random(seed);rr=random.Random(seed+1)
    ck=torch.load(path,weights_only=True,map_location='cpu');cfg=Config(**ck['config']);t=UnicodeHybrid(ck['chars'],ck['merges'])
    m=MiniMoE(cfg,ck['context']);m.load_state_dict(ck['state']);train,held=pair_split()
    prior=[row(t,*item) for item in tasks('train')];replay={k:pack(v,t) for k,v in corpus(1,80).items()};old={k:pack(v,t) for k,v in corpus(90,100).items()}
    test={f'{marked}/{minimum}':[question(a,b,minimum,marked,True) for x,y in held for a,b in ((x,y),(y,x))] for marked in (False,True) for minimum in (False,True)}
    def assess():
        return dict(fresh={k:diagnostic(m,t,v) for k,v in test.items()},prior=diagnostic(m,t,tasks('test')+tasks('paraphrase')),retention={k:v['loss'] for k,v in evaluate(m,old).items()})
    before=assess();print('before',json.dumps(before),flush=True);opt=torch.optim.AdamW(m.parameters(),lr=.0005);targets=language=0
    for step in range(steps):
        m.train();rows=[rng.choice(prior) for _ in range(8)]
        for i in range(8):
            a,b=rng.choice(train)
            if rng.randrange(2):a,b=b,a
            marked=bool((i//2)%2)
            if i<4:
                n=a if i%2 else b;rows.append(row(t,'输出数字：'+numeral(n,marked),str(n)))
            else:
                rows.append(row(t,*question(a,b,bool(i%2),marked)))
        x,y=batch(rows);z,aux,_=m(x);loss=weighted_loss(z,y,eos_weight)+.05*aux;targets+=int((y!=-100).sum())
        b=torch.stack([rr.choice(v) for v in replay.values()]);z,aux,_=m(b[:,:-1]);loss+=.5*(F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux);language+=b[:,1:].numel()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if (step+1)%8==0:print('step',step+1,'loss',float(loss.detach()),flush=True)
    after=assess();out.mkdir(parents=True,exist_ok=True);dest=out/'candidate.pt';torch.save(dict(ck,state=m.state_dict()),dest)
    clone=MiniMoE(cfg,ck['context']);clone.load_state_dict(torch.load(dest,weights_only=True)['state']);clone.eval();m.eval()
    with torch.no_grad():torch.testing.assert_close(clone(x)[0],m(x)[0])
    r=dict(scope='reused Sprint30 development set; synthetic arithmetic; compare separately with matched seed and updates',eos_weight=eos_weight,params=sum(p.numel() for p in m.parameters()),steps=steps,seed=seed,targets=targets,replay_targets=language,before=before,after=after,base_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),candidate_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),reload=True)
    (out/'results.json').write_text(json.dumps(r,indent=2));print('after',json.dumps(after),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=24,choices=range(1,301));p.add_argument('--eos-weight',type=float,default=.5);a=p.parse_args();run(a.checkpoint,a.out,a.steps,eos_weight=a.eos_weight)
