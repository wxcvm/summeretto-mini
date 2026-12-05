"""Held-out task diagnostic: free generation versus answer-choice likelihood."""
import argparse, hashlib, json, random
from pathlib import Path
import torch
from model import Dense, UnicodeHybrid, batch
from decoder import decode

def cases():
    rng = random.Random(808)
    out = []
    for a in range(31, 41):
        for b in (6, 9):
            for sign in (1, -1):
                y = a + sign*b
                q = f'Q: {a} {"+" if sign == 1 else "-"} {b} = ?\nA: '
                choices = [str(y+d) for d in (-2,-1,0,1)]
                rng.shuffle(choices)
                out.append(dict(group='arithmetic', prompt=q, answer=str(y), choices=choices))
    for a in range(41, 51):
        for b in (7, 8):
            y = a-b
            q = f'原有{a}本书，借出{b}本，还剩多少本？\n答案：'
            choices = [str(y+d) for d in (-2,-1,0,1)]
            rng.shuffle(choices)
            out.append(dict(group='word_problem',prompt=q,answer=str(y),choices=choices))
    return out

@torch.inference_mode()
def choice_scores(m,t,q,choices):
    prefix=t.encode(q,bos=True)
    rows=[]
    for s in choices:
        a=prefix+t.encode(s+'\n',eos=True)
        if len(a)>m.context: raise ValueError('Context overflow')
        x=torch.tensor(a[:-1]);y=torch.tensor(a[1:]);y[:len(prefix)-1]=-100
        rows.append((x,y))
    x,y=batch(rows);z=m(x).log_softmax(-1);mask=y!=-100
    values=z.gather(-1,y.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)
    return ((values*mask).sum(1)/mask.sum(1)).tolist()

def run(path, prompts):
    c=torch.load(path,map_location='cpu',weights_only=True)
    t=UnicodeHybrid(c['chars'],c['merges']);m=Dense(t.vocab,context=c['context'],layers=c['layers']);m.load_state_dict(c['state']);m.eval()
    details=[]
    for row in prompts:
        q=row['prompt'];s=choice_scores(m,t,q,row['choices']);choice=row['choices'][max(range(len(s)),key=s.__getitem__)]
        g=decode(m,t,q,False,n=12)
        details.append(dict(**row,scores=s,selected=choice,generated=g['text'],valid_utf8=g['valid_utf8'],choice_correct=choice==row['answer'],free_correct=g['text'].strip()==row['answer']))
    summary={}
    for k in sorted({r['group'] for r in details}):
        rs=[r for r in details if r['group']==k];summary[k]=dict(n=len(rs),choice=sum(r['choice_correct'] for r in rs),free=sum(r['free_correct'] for r in rs),utf8=sum(r['valid_utf8'] for r in rs))
    return dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),parameters=sum(p.numel() for p in m.parameters()),context=m.context,summary=summary,details=details)

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);prompts=cases();r=dict(scope='new synthetic arithmetic prompts; not broad reasoning',chance=0.25,base=run(a.base,prompts),candidate=run(a.candidate,prompts));a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:r[k]['summary'] for k in ('base','candidate')},indent=2))
if __name__=='__main__': main()
