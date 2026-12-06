"""Independent-process CPU continuation with pinned corpus and runtime metadata."""
import argparse, hashlib, json, os, random, sysconfig, tempfile
from pathlib import Path
import torch
from torch.nn import functional as F
from model import UnicodeHybrid
from budget11 import Config
from moe12 import MiniMoE

TRAIN=('bisect','heapq','textwrap','functools','statistics','copy','types','enum','weakref')
HELD=('decimal','stringprep')

def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def atomic(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

def manifest(t,root,context,seed,lr,threads):
    return dict(version=1,config_context=context,seed=seed,lr=lr,threads=threads,torch=str(torch.__version__),chars=t.chars,merges=t.bpe.merges,train=list(TRAIN),held=list(HELD),sources={k:digest(root/(k+'.py')) for k in TRAIN+HELD})

def windows(t,root,names,n):
    rows=[]
    for name in names:
        ids=t.encode((root/(name+'.py')).read_text(encoding='utf-8'),bos=True,eos=True)
        rows.extend(torch.tensor(ids[i:i+n+1]) for i in range(0,len(ids)-n,n))
    if not rows:raise ValueError('no full training windows')
    return rows

def restore(ck,context,lr,expected):
    if 'resume41' in ck:
        meta=ck['resume41']
        if meta['manifest']!=expected or ck['context']!=context:raise ValueError('resume manifest mismatch')
        if not isinstance(meta['step'],int) or meta['step']<0:raise ValueError('invalid step')
    elif 'optimizer' in ck:raise ValueError('unsupported optimizer checkpoint: explicit migration required')
    if ck['config']['vocab']!=len(ck['chars'])+259+len(ck['merges']):raise ValueError('vocabulary mismatch')
    with torch.device('meta'):m=MiniMoE(Config(**ck['config']),context)
    m.load_state_dict(ck['state'],assign=True);m.head.weight=m.emb.weight
    opt=torch.optim.AdamW(m.parameters(),lr=lr,foreach=False)
    if 'resume41' in ck:
        opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng'])
    return m,opt,ck.get('resume41',{}).get('step',0)

def update(m,opt,data,seed,step):
    m.train();b=random.Random(seed+step).choice(data).unsqueeze(0)
    z,aux,_=m(b[:,:-1]);y=b[:,1:];loss=F.cross_entropy(z.flatten(0,1),y.reshape(-1))+.05*aux
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False);opt.step();opt.zero_grad(set_to_none=True)
    return dict(step=step+1,loss=float(loss.detach()),targets=y.numel())

@torch.inference_mode()
def assess(m,data):
    m.eval();loss=correct=n=0
    for b in data:
        z=m(b[None,:-1])[0];y=b[None,1:];loss+=F.cross_entropy(z.flatten(0,1),y.reshape(-1),reduction='sum').item();correct+=int((z.argmax(-1)==y).sum());n+=y.numel()
    return dict(loss=loss/n,correct=correct,tokens=n)

def run(path,out,steps,root,context=1024,seed=4141,lr=.0001,threads=2,expected_sha=None):
    if steps<1 or context<1 or threads<1:raise ValueError('invalid training options')
    dest=out/'resume.pt'
    if path.resolve()==dest.resolve() or dest.exists():raise ValueError('output checkpoint already exists; use new directory')
    base_hash=digest(path)
    if expected_sha and base_hash!=expected_sha:raise ValueError('checkpoint digest mismatch')
    torch.set_num_threads(threads);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True);t=UnicodeHybrid(ck['chars'],ck['merges']);meta=manifest(t,root,context,seed,lr,threads)
    config=ck['config'];m,opt,start=restore(ck,context,lr,meta);del ck
    train=windows(t,root,TRAIN,context);pool=windows(t,root,HELD,context);held=random.Random(seed+1).sample(pool,min(4,len(pool)))
    before=assess(m,held);records=[]
    for i in range(start,start+steps):
        r=update(m,opt,train,seed,i);records.append(r);print(json.dumps(r),flush=True)
    after=assess(m,held)
    payload=dict(config=config,context=context,chars=t.chars,merges=t.bpe.merges,state=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),resume41=dict(step=start+steps,manifest=meta))
    atomic(dest,payload)
    result=dict(params=sum(p.numel() for p in m.parameters()),context=context,vocab=t.vocab,start=start,steps=steps,targets=steps*context,before=before,after=after,records=records,train_windows=len(train),held_windows=len(held),base_sha256=base_hash,checkpoint_sha256=digest(dest),optimizer_resumed=start>0,manifest=meta)
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='manifest'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=2);p.add_argument('--context',type=int,default=1024);p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));p.add_argument('--expected-sha');a=p.parse_args();run(a.checkpoint,a.out,a.steps,a.stdlib,a.context,expected_sha=a.expected_sha)
