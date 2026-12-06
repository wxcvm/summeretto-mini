"""4096-token training and separate next-digit recall diagnostic."""
import argparse,json,random,sysconfig
from dataclasses import asdict
from pathlib import Path
import torch
from model import UnicodeHybrid
from train43 import migrate,tokenizer_growth,chinese
from resume41 import digest,atomic,windows,update
from vocab42 import measure
TRAIN=('typing','dataclasses','inspect','pydoc','argparse','tokenize','collections/__init__')
HELD=('gzip','bz2')

def cases(t,length,seed=4401):
    rng=random.Random(seed);f=t.encode('无关记录。')
    for _ in range(4):
        n=rng.randrange(10);p=t.encode('记录密码：'+str(n)+'。',bos=True);s=t.encode('密码：');k=length-len(p)-len(s);y=t.encode(str(n))
        if k<0 or len(y)!=1:raise ValueError('invalid length or digit token')
        yield p+(f*((k+len(f)-1)//len(f)))[:k]+s,y[0]

@torch.inference_mode()
def recall(m,t):
    m.eval();out={}
    for n in (128,1024,4096):
        out[str(n)]=sum(int(m(torch.tensor([x]))[0][0,-1].argmax())==y for x,y in cases(t,n))
    return out

def run(path,out,root,expected,steps=2,size=8192):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if digest(path)!=expected:raise ValueError('checkpoint digest mismatch')
    if (out/'resume.pt').exists():raise ValueError('output exists')
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');old=UnicodeHybrid(ck['chars'],ck['merges']);zh=list(chinese());random.Random(4444).shuffle(zh)
    new=tokenizer_growth(old,[(root/(k+'.py')).read_text(encoding='utf-8') for k in TRAIN],zh,size);m,opt,c,_=migrate(ck,old,new,4096);del ck
    print('vocab',old.vocab,new.vocab,flush=True)
    held=[]
    for k in HELD:
        s=(root/(k+'.py')).read_text(encoding='utf-8');held.extend(s[i:i+256] for i in (0,256,512,768))
    before=measure(m,new,held);rb=recall(m,new);print('before',before,rb,flush=True)
    code=windows(new,root,TRAIN,4096);stream=new.encode(''.join(zh),bos=True,eos=True);zr=[torch.tensor(stream[i:i+4097]) for i in range(0,len(stream)-4096,4096)]
    records=[]
    for i in range(steps):
        r=update(m,opt,code if i%2==0 else zr,4445,i);records.append(r);print(r,flush=True)
    after=measure(m,new,held);ra=recall(m,new);print('after',after,ra,flush=True)
    out.mkdir(parents=True,exist_ok=True);payload=dict(config=asdict(c),context=4096,chars=new.chars,merges=new.bpe.merges,state=m.state_dict());meta=dict(step=steps,seed=4445,sources={k:digest(root/(k+'.py')) for k in TRAIN+HELD})
    atomic(out/'weights-only.pt',payload);atomic(out/'resume.pt',dict(payload,optimizer=opt.state_dict(),rng=torch.get_rng_state(),train44=meta))
    result=dict(base_sha256=expected,params=sum(p.numel() for p in m.parameters()),old_vocab=old.vocab,new_vocab=new.vocab,context=4096,steps=steps,targets=4096*steps,before=before,after=after,retrieval_before=rb,retrieval_after=ra,records=records,metadata=meta,checkpoint_sha256=digest(out/'resume.pt'),weights_sha256=digest(out/'weights-only.pt'))
    (out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));p.add_argument('--steps',type=int,default=2,choices=range(1,33));p.add_argument('--size',type=int,default=8192);a=p.parse_args();run(a.checkpoint,a.out,a.stdlib,a.expected_sha,a.steps,a.size)
