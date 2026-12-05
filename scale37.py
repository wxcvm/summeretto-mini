"""100M CPU smoke training with the existing real tokenizer vocabulary."""
import argparse, json, random, sysconfig, time, resource
from dataclasses import asdict, replace
from pathlib import Path
import torch
from torch.nn import functional as F
from moe12 import MiniMoE
from model import UnicodeHybrid
from scale36 import PLAN100, TRAIN36
from pretrain33 import source_data, assess, sha

TEST37 = ('tokenize', 'argparse')

def config_for(vocab):
    return replace(PLAN100, vocab=vocab)

def run(path, out, steps, root):
    torch.set_num_threads(2); torch.manual_seed(3737); rng=random.Random(3737)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    t=UnicodeHybrid(ck['chars'],ck['merges']); del ck
    cfg=config_for(t.vocab); n=256
    assert not set(TRAIN36)&set(TEST37)
    train=source_data(root,TRAIN36,t,n); test=source_data(root,TEST37,t,n)
    g=torch.Generator().manual_seed(3738)
    held={k:v[torch.randperm(len(v),generator=g)[:2]] for k,v in test.items()}
    assert all(len(v)==2 for v in held.values())
    m=MiniMoE(cfg,n); params=sum(p.numel() for p in m.parameters())
    assert params==cfg.budget(n)['total_params'] and params>=100_000_000
    before=assess(m,held); print('before',json.dumps(before),flush=True)
    initial=m.emb.weight.detach().clone(); opt=torch.optim.AdamW(m.parameters(),lr=.0003,foreach=False)
    records=[]; start=time.perf_counter()
    for i in range(steps):
        m.train(); key=('code','docs')[i%2]; b=rng.choice(train[key]).unsqueeze(0)
        z,aux,_=m(b[:,:-1]); loss=F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))+.05*aux
        opt.zero_grad(set_to_none=True); loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
        opt.step(); opt.zero_grad(set_to_none=True)
        r=dict(step=i+1,domain=key,loss=float(loss.detach()),grad_norm=float(norm),targets=n)
        records.append(r); print(json.dumps(r),flush=True)
        del z,aux,loss,norm
    elapsed=time.perf_counter()-start; del opt
    change=(m.emb.weight.detach()-initial).abs().max().item(); assert change>0
    after=assess(m,held); m.eval()
    probe=b[:,:-1]
    with torch.no_grad(): reference=m(probe)[0].clone()
    out.mkdir(parents=True,exist_ok=True); dest=out/'candidate.pt'
    torch.save(dict(config=asdict(cfg),context=n,chars=t.chars,merges=t.bpe.merges,state=m.state_dict()),dest)
    del m
    saved=torch.load(dest,weights_only=True,map_location='cpu',mmap=True)
    with torch.device('meta'): clone=MiniMoE(cfg,n)
    clone.load_state_dict(saved['state'],assign=True); clone.head.weight=clone.emb.weight; clone.eval()
    with torch.no_grad(): torch.testing.assert_close(clone(probe)[0],reference)
    data=dict(scope='fresh initialization; existing tokenizer; CPU smoke training, not a quality milestone',config=asdict(cfg),params=params,context=n,steps=steps,targets=steps*n,before=before,after=after,records=records,embedding_max_change=change,seconds=elapsed,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,reload=True,checkpoint_sha256=sha(dest),tokenizer_source_sha256=sha(path),train_modules=TRAIN36,test_modules=TEST37,source_hashes={k:sha(root/(k+'.py')) for k in TRAIN36+TEST37},license_sha256=sha(root/'LICENSE.txt'))
    (out/'results.json').write_text(json.dumps(data,indent=2)); print('after',json.dumps(after),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--steps',type=int,default=4,choices=range(2,33));p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));a=p.parse_args();run(a.checkpoint,a.out,a.steps,a.stdlib)
