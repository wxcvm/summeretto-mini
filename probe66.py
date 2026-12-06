import json,sys,torch
from pathlib import Path
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid
from train53 import restore
from train58 import fast_recent,evaluate
from train51 import batch
from train50 import selected
from train54 import chunks
from train64 import load
from resume41 import digest
p=Path(sys.argv[1]); mode=sys.argv[2];torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
ck=torch.load(p,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges'])
if mode=='reload':
    m,opt,n=load(ck);w=torch.load(p.parent/'weights-only.pt',weights_only=True,mmap=True,map_location='cpu');assert all(torch.equal(v,w['state'][k]) for k,v in ck['state'].items());assert ck['attention53']==w['attention53'];m.eval()
    with torch.no_grad():z=m(torch.tensor([t.encode('return x',bos=True)]))[0]
    print(json.dumps(dict(slots=len(opt.state),frozen_prefix=n,tied=m.head.weight is m.emb.weight,finite=bool(torch.isfinite(z).all()),tensors_equal=True,sha256=digest(p))));sys.exit()
with torch.device('meta'):m=MiniMoE(Config(**ck['config']),ck['context'])
m.load_state_dict(ck['state'],assign=True);m.head.weight=m.emb.weight;restore(m,ck);fast_recent(m,ck['attention53']['blocks']);m.eval()
if mode=='math':print(json.dumps(evaluate(m,t),ensure_ascii=False));sys.exit()
n=int(mode);held=bool(int(sys.argv[3]));x,y=batch(t,n,58992,held);ok=0
with torch.inference_mode():
    for a,b in chunks(x,y):
        z,_=selected(m,a,torch.tensor([n-1]));ok+=int((z[:,0].argmax(-1)==b).sum())
print(json.dumps(dict(length=n,held=held,correct=ok,n=10)))
