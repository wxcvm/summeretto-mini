"""Numerical study only, random tokens; no semantic evaluation."""
import argparse,json,hashlib
from pathlib import Path
import torch
from budget11 import Config
from moe12 import MiniMoE
from cache14 import forward_cached,cache_bytes
from cache16 import forward_mixed,storage_bytes

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2); c=torch.load(a.checkpoint,weights_only=True,map_location='cpu');m=MiniMoE(Config(**c['config']),1024).eval();m.load_state_dict(c['state']); records=[]
    for seed in (1515,1616,1717):
        ids=torch.randint(0,c['config']['vocab'],(1,1024),generator=torch.Generator().manual_seed(seed));chunks=ids.split(128,dim=1);cache=None;ref=[]
        for x in chunks:
            z,cache=forward_cached(m,x,cache);ref.append(z)
        ref=torch.cat(ref,1);size=cache_bytes(cache)
        for modes in [('int8','int8'),('fp16','int8'),('int8','fp16'),('fp16','fp16')]:
            cache=None;out=[]
            for x in chunks:
                z,cache=forward_mixed(m,x,cache,modes);out.append(z)
            z=torch.cat(out,1);err=(ref-z).abs();records.append(dict(seed=seed,modes=modes,fp32_bytes=size,storage_bytes=storage_bytes(cache),max_error=err.max().item(),mean_error=err.mean().item(),argmax_agreement=int((z.argmax(-1)==ref.argmax(-1)).sum()),tokens=ids.numel()))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(dict(scope='numerical random-token probe; no trained context extension',checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),params=sum(p.numel() for p in m.parameters()),records=records),indent=2));print(a.out.read_text())
if __name__=='__main__':main()
