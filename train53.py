"""Layer-wise recent attention ablation with balanced recall supervision."""
import argparse,json,time,types
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from train43 import migrate
from train50 import recent_attention,selected
from train51 import batch
from resume41 import digest,atomic


def install(m,blocks):
    if len(blocks)!=len(m.layers) or any(type(b) is not int or b<1 for b in blocks):
        raise ValueError('invalid layer block sizes')
    for layer,b in zip(m.layers,blocks):
        def forward(self,x,b=b):return recent_attention(self,x,b)
        layer.attn.forward=types.MethodType(forward,layer.attn)
    return m


def restore(m,ck):
    meta=ck.get('attention53',{})
    if meta.get('kind')!='layerwise-recent-dyadic':raise ValueError('invalid architecture metadata')
    return install(m,meta['blocks'])


@torch.inference_mode()
def assess(m,t):
    m.eval();out={}
    for n in (64,128,256,512,1024):
        for held in (False,True):
            x,y=batch(t,n,53991,held);z,_=selected(m,x,torch.tensor([n-1]));p=z[:,0].argmax(-1)
            out[f'{n}/{held}']=dict(correct=int((p==y).sum()),n=10,distinct=int(p.unique().numel()),loss=float(F.cross_entropy(z[:,0],y)))
    return out


def run(path,out,expected,blocks,steps):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);del ck
    install(m,blocks);arch=dict(kind='layerwise-recent-dyadic',blocks=blocks)
    before=assess(m,t);print('before',json.dumps(before),flush=True)
    for g in opt.param_groups:g['lr']=.0003
    records=[];tick=time.perf_counter()
    for i in range(steps):
        n=(128,512,1024)[i%3];x,y=batch(t,n,5353+i);m.train();z,a=selected(m,x,torch.tensor([n-1]));loss=F.cross_entropy(z[:,0],y)+.05*a
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
        records.append(dict(step=i+1,length=n,targets=y.numel(),input_tokens=x.numel(),loss=float(loss.detach())));print(records[-1],flush=True)
    elapsed=time.perf_counter()-tick;out.mkdir(parents=True,exist_ok=True)
    payload=dict(config=asdict(c),context=m.context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),attention53=arch)
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train53=dict(steps=steps,seed=5353,lr=.0003,base_sha256=expected)))
    after=assess(m,t)
    result=dict(params=sum(p.numel() for p in m.parameters()),vocab=t.vocab,context=m.context,blocks=blocks,steps=steps,targets=sum(r['targets'] for r in records),input_tokens=sum(r['input_tokens'] for r in records),seconds=elapsed,before=before,after=after,records=records,base_sha256=expected,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print('after',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--blocks',type=int,nargs='+',required=True);p.add_argument('--steps',type=int,default=6,choices=range(1,65));a=p.parse_args();run(a.checkpoint,a.out,a.expected_sha,a.blocks,a.steps)
