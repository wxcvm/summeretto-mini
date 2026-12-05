"""Synthetic capacity comparison, not a historical-weight upgrade."""
import argparse, json, random, hashlib
from pathlib import Path
import torch
from model import Dense, UnicodeHybrid, rows, batch, evaluate
from tokenizer import ByteBPE
from decoder import decode


def corpus(start, stop):
    out = {k: [] for k in ('zh', 'en', 'code')}
    for i in range(start, stop):
        out['zh'] += [f'第{i}组记录包含{i+3}项观察。记录时先核对单位，再比较结果。', f'仓库原有{i+8}个零件，取走{i}个以后，还剩8个。', f'编号{i}的实验需要先检查仪器，然后保存测量数据。']
        out['en'] += [f'Record {i} includes {i+3} observations. Verify the units before comparing results.', f'A shelf contains {i+8} boxes. Removing {i} leaves 8 boxes.', f'For experiment {i}, inspect the instrument and save the measurements.']
        out['code'] += [f'def offset_{i}(x):\n    return x + {i}\n', f'def limit_{i}(x):\n    return min(x, {i})\n', f'def scale_{i}(x):\n    return x * {i}\n']
    return out


def run(width, seed, steps, t, train, valid, test):
    torch.manual_seed(seed); rng = random.Random(seed)
    m = Dense(t.vocab, width=width, context=96, layers=3)
    tr,va,te=({k:rows(v,t) for k,v in data.items()} for data in (train,valid,test))
    before = evaluate(m,te,test)
    opt = torch.optim.AdamW(m.parameters(),lr=0.001)
    best = (float('inf'), 0, None); targets=0
    for step in range(1,steps+1):
        m.train(); x,y=batch([rng.choice(tr[k]) for k in tr for _ in range(3)])
        opt.zero_grad(); loss=torch.nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=-100)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True); opt.step()
        targets += int((y!=-100).sum())
        if step % 20 == 0 or step == steps:
            v=evaluate(m,va,valid); score=sum(d['loss'] for d in v.values())/len(v)
            if score<best[0]: best=(score,step,{k:w.detach().clone() for k,w in m.state_dict().items()})
    m.load_state_dict(best[2]); m.eval()
    after=evaluate(m,te,test)
    outputs=[]
    for i in range(90,96):
        q=f'def offset_{i}(x):\n    '; expected=f'return x + {i}'
        g=decode(m,t,q,False,n=24); outputs.append(dict(prompt=q,expected=expected,generated=g['text'],exact=g['text'].strip()==expected))
    return dict(width=width,seed=seed,params=sum(p.numel() for p in m.parameters()),steps=steps,selected_step=best[1],target_tokens=targets,validation_loss=best[0],before=before,after=after,code_exact=sum(g['exact'] for g in outputs),code_n=len(outputs),outputs=outputs)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=80,choices=range(20,201)); p.add_argument('--out',type=Path,default=Path('outputs/pretrain10.json')); a=p.parse_args()
    torch.set_num_threads(2)
    train,valid,test=corpus(1,80),corpus(80,90),corpus(90,100)
    flat=lambda d:[s for group in d.values() for s in group]
    assert not set(flat(train)) & set(flat(valid)+flat(test)) and not set(flat(valid)) & set(flat(test))
    chars=sorted({c for s in flat(train) for c in s if not c.isascii()})
    bpe=ByteBPE.train([s for s in flat(train) if s.isascii()],vocab=384); t=UnicodeHybrid(chars,bpe.merges)
    r=dict(scope='synthetic template data; held-out numbers, not unseen task families; fresh initialization',vocab=t.vocab,context=96,docs={k:len(flat(v)) for k,v in [('train',train),('validation',valid),('test',test)]},corpus_sha256=hashlib.sha256(json.dumps(train,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),runs=[])
    for width in (64,128):
        r['runs'].append(run(width,1010,a.steps,t,train,valid,test))
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(r,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
