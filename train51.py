"""Balanced counterfactual digit recall curriculum, with separate held templates."""
import argparse,json,random,time,sysconfig,resource
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate
from train50 import restore,selected
from resume41 import digest,atomic
from vocab42 import measure

LENGTHS=(64,128,256,512,1024)
SEED=5151

def batch(t,n,seed,held=False):
    rng=random.Random(seed)
    prefix,suffix,words=('档案编号：','请回答编号：',('背景说明。','普通文字。','无关信息。')) if held else ('记录密码：','密码：',('无关记录。','其他文字。','日常信息。'))
    digits=[t.encode(str(i)) for i in range(10)]
    if any(len(d)!=1 for d in digits) or len({d[0] for d in digits})!=10:raise ValueError('digit tokenizer incompatible')
    start=t.encode(prefix,bos=True);end=t.encode(suffix);dot=t.encode('。');k=n-len(start)-len(end)-len(dot)-1
    if k<0:raise ValueError('context too short')
    filler=[]
    while len(filler)<k:filler.extend(t.encode(rng.choice(words)))
    # Counterfactual rows have identical positions and distractors; only the recorded digit differs.
    order=list(range(10));random.Random(seed ^ 0x5151).shuffle(order)
    x=torch.tensor([start+digits[i]+dot+filler[:k]+end for i in order]);y=torch.tensor([digits[i][0] for i in order]);return x,y

@torch.inference_mode()
def assess(m,t):
    m.eval();out={};digits=torch.tensor([t.encode(str(i))[0] for i in range(10)])
    for n in LENGTHS:
        for held in (False,True):
            correct=restricted=0;nll=0.;preds=[];margin=[]
            for seed in (51991,51992):
                x,y=batch(t,n,seed,held);z,_=selected(m,x,torch.tensor([n-1]));z=z[:,0];p=z.argmax(-1);q=digits[z[:,digits].argmax(-1)]
                correct+=int((p==y).sum());restricted+=int((q==y).sum());nll+=F.cross_entropy(z,y,reduction='sum').item();preds.extend(p.tolist())
                v=z[:,digits];idx=(y[:,None]==digits).long().argmax(-1);target=v.gather(1,idx[:,None]).squeeze(1);other=v.masked_fill(F.one_hot(idx,10).bool(),-torch.inf).amax(-1);margin.extend((target-other).tolist())
            out[f'{n}/{held}']=dict(n=20,free=correct,digit_only=restricted,distinct=len(set(preds)),loss=nll/20,mean_digit_margin=sum(margin)/20)
    return out

def run(path,out,expected,steps,lr):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,map_location='cpu',mmap=True);t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);restore(m,ck);arch=ck['attention50'];del ck
    root=Path(sysconfig.get_path('stdlib'));held=[(root/(k+'.py')).read_text(encoding='utf-8')[:512] for k in ('glob','fnmatch')]
    before=assess(m,t);source_before=measure(m,t,held);print('before',json.dumps(before),source_before,flush=True)
    for g in opt.param_groups:g['lr']=lr
    records=[];tick=time.perf_counter()
    for i in range(steps):
        n=(64,128,256)[min(2,i//max(1,steps//3))];x,y=batch(t,n,SEED+i);m.train();z,a=selected(m,x,torch.tensor([n-1]));z=z[:,0];loss=F.cross_entropy(z,y)+.05*a
        opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        r=dict(step=i+1,length=n,targets=y.numel(),input_tokens=x.numel(),loss=float(loss.detach()),grad_norm=float(norm));records.append(r);print(r,flush=True)
    elapsed=time.perf_counter()-tick;out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention50=arch)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train51=dict(steps=steps,seed=SEED,lr=lr,base_sha256=expected)))
    after=assess(m,t);source_after=measure(m,t,held)
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=m.context,steps=steps,targets=sum(r['targets'] for r in records),input_tokens=sum(r['input_tokens'] for r in records),lr=lr,seconds=elapsed,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,before=before,after=after,source_before=source_before,source_after=source_after,source_hashes={k:digest(root/(k+'.py')) for k in ('glob','fnmatch')},records=records,base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print('after',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=24,choices=range(3,97));p.add_argument('--lr',type=float,default=.0003);a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.steps,a.lr)
