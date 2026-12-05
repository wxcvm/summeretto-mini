"""CPU checkpoint/resume with deterministic step sampling and atomic saves."""
import argparse, hashlib, json, os, random, resource, sysconfig, time
from pathlib import Path
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid
from scale36 import TRAIN36
from scale37 import TEST37
from pretrain33 import source_data, assess
FRESH = ('dis', 'pydoc')
SEED = 3838
LR = .0002

def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        torch.save(payload, f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def restore(ck):
    with torch.device('meta'):
        m = MiniMoE(Config(**ck['config']), ck['context'])
    m.load_state_dict(ck['state'], assign=True)
    m.head.weight = m.emb.weight
    opt = torch.optim.AdamW(m.parameters(), lr=LR, foreach=False)
    if 'resume38' in ck:
        opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['rng'])
    return m, opt

def update(m, opt, train, step):
    m.train()
    key = ('code', 'docs')[step % 2]
    b = random.Random(SEED + step).choice(train[key]).unsqueeze(0)
    z, aux, _ = m(b[:, :-1])
    loss = F.cross_entropy(z.flatten(0, 1), b[:, 1:].reshape(-1)) + .05 * aux
    opt.zero_grad(set_to_none=True); loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True, foreach=False)
    opt.step(); opt.zero_grad(set_to_none=True)
    return dict(step=step + 1, domain=key, loss=float(loss.detach()), grad_norm=float(norm), targets=b.size(1)-1)

def run(path, out, steps, root):
    torch.set_num_threads(2); torch.manual_seed(SEED)
    if path.resolve() == (out/'resume.pt').resolve():
        raise ValueError('choose a new output directory')
    ck = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    t = UnicodeHybrid(ck['chars'], ck['merges']); n = ck['context']
    assert t.vocab == ck['config']['vocab']
    sources = {k: digest(root/(k+'.py')) for k in TRAIN36+TEST37+FRESH}
    manifest = dict(sources=sources, license=digest(root/'LICENSE.txt'), seed=SEED, lr=LR,
                    torch=str(torch.__version__), threads=2, context=n, chars=ck['chars'], merges=ck['merges'])
    if 'resume38' in ck and ck['resume38']['manifest'] != manifest:
        raise ValueError('resume data or runtime mismatch')
    start = ck.get('resume38', {}).get('step', 0)
    train=source_data(root,TRAIN36,t,n)
    def hold(names, seed):
        data=source_data(root,names,t,n); g=torch.Generator().manual_seed(seed)
        return {k:v[torch.randperm(len(v),generator=g)[:2]] for k,v in data.items()}
    held=hold(TEST37,3738); fresh=hold(FRESH,3839)
    m,opt=restore(ck); config=ck['config']; del ck
    def evaluation(): return dict(previous=assess(m,held), fresh=assess(m,fresh))
    before=evaluation(); records=[]; tick=time.perf_counter()
    for step in range(start,start+steps):
        r=update(m,opt,train,step); records.append(r); print(json.dumps(r),flush=True)
    elapsed=time.perf_counter()-tick
    after=evaluation(); out.mkdir(parents=True,exist_ok=True); dest=out/'resume.pt'
    save_atomic(dest,dict(config=config,context=n,chars=t.chars,merges=t.bpe.merges,
                          state=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                          resume38=dict(step=start+steps,manifest=manifest)))
    result=dict(scope='continued CPU training, optimizer reset on first legacy import; small dev sets',
                params=sum(p.numel() for p in m.parameters()), start=start, steps=steps, targets=steps*n,
                optimizer_resumed=start>0,before=before,after=after,records=records,seconds=elapsed,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                base_sha256=digest(path),checkpoint_sha256=digest(dest),checkpoint_bytes=dest.stat().st_size)
    (out/'results.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=4,choices=range(1,33));p.add_argument('--stdlib',type=Path,default=Path(sysconfig.get_path('stdlib')));a=p.parse_args();run(a.checkpoint,a.out,a.steps,a.stdlib)
