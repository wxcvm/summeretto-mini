"""Grounded response integration probe on generated temporal facts."""
import argparse, hashlib, json, random, tempfile
from pathlib import Path
import torch
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid
from memory20 import Fact
from memory21 import TemporalMemory
from grounded22 import answer, StyleScorer


def run(checkpoint):
    torch.set_num_threads(2)
    c=torch.load(checkpoint, map_location='cpu', weights_only=True)
    m=MiniMoE(Config(**c['config']),c['context']).eval(); m.load_state_dict(c['state'])
    t=UnicodeHybrid(c['chars'],c['merges']); scorer=StyleScorer(m,t)
    counts={s:dict(n=0,correct=0,evidence=0,render=0) for s in ('found','missing','conflict')}
    styles={'0':0,'1':0,'fallback':0}; calls=0
    for seed in (2201,2202,2203):
        rng=random.Random(seed)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'m.db'; mem=TemporalMemory(path); cases=[]
            for i in range(32):
                key=('键' if i%2 else 'key')+str(i); old=Fact(key,'old','a'); new=Fact(key,str(rng.randrange(10000)),'a')
                mem.revise(old,0); mem.revise(new,10,20)
                if i%4==0:
                    other=Fact(key,'different','b'); mem.revise(other,10,20)
                    cases.append((key,15,'conflict',None,{new,other}))
                elif i%4==1:
                    cases.append((key,25,'missing',None,set()))
                elif i%4==2:
                    cases.append((key,5,'found',old.value,{old}))
                else:
                    cases.append((key,15,'found',new.value,{new}))
            mem=TemporalMemory(path)
            for key,at,status,value,evidence in cases:
                r=answer(mem,key,at,scorer); q=counts[status]; q['n']+=1
                q['correct']+=int((r.status,r.value)==(status,value));q['evidence']+=int(set(r.evidence)==evidence)
                if status=='found':
                    q['render']+=int(json.loads(r.text.split(': ',1)[1])==value)
                    styles[str(r.style) if r.style is not None else 'fallback']+=1; calls+=1
                else:
                    q['render']+=int(r.style is None and r.text==('No active record.' if status=='missing' else 'Conflicting active records.'))
    return dict(scope='exact-key integration; neural scorer selects presentation only',checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),params=sum(p.numel() for p in m.parameters()),context=m.context,counts=counts,style_calls=calls,styles=styles)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=run(a.checkpoint);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2));print(a.out.read_text())
    assert all(q['n']==q['correct']==q['evidence']==q['render'] for q in r['counts'].values())
