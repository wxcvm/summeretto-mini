"""Bounded numeric and CPU timing probe for paged cache."""
import argparse,json,time,statistics
from pathlib import Path
import torch
from budget11 import Config
from moe12 import MiniMoE
from cache14 import forward_cached,cache_bytes
from cache17 import forward_paged

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(1717)
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=True);m=MiniMoE(Config(**c['config']),4096).eval();m.load_state_dict(c['state'])
    ids=torch.randint(0,c['config']['vocab'],(1,4096));ref=[];cache=None;start=time.perf_counter()
    for x in ids.split(128,1):
        z,cache=forward_cached(m,x,cache);ref.append(z)
    ref=torch.cat(ref,1);ref_time=time.perf_counter()-start;out=[];pg=None;start=time.perf_counter()
    for x in ids.split(128,1):
        z,pg=forward_paged(m,x,pg);out.append(z)
    out=torch.cat(out,1);paged_time=time.perf_counter()-start
    torch.testing.assert_close(out,ref,atol=2e-5,rtol=2e-5)
    r=dict(params=sum(p.numel() for p in m.parameters()),tokens=4096,max_error=(out-ref).abs().max().item(),argmax_agreement=int((out.argmax(-1)==ref.argmax(-1)).sum()),reference_bytes=cache_bytes(cache),paged_bytes=pg.allocated_bytes(),reference_seconds=ref_time,paged_seconds=paged_time,decode_timing={})
    for label,fn in [('append',forward_cached),('paged',forward_paged)]:
        times=[]
        for trial in range(4):
            _,cc=fn(m,ids[:,:512]);start=time.perf_counter()
            for x in ids[:,512:544].split(1,1): _,cc=fn(m,x,cc)
            if trial:times.append(time.perf_counter()-start)
        r['decode_timing'][label]=statistics.median(times)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if __name__=='__main__':main()
