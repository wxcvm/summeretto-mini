"""Compare actual model, optimizer and RNG tensors across resumptions."""
import argparse,json
from pathlib import Path
import torch
from train68 import check_cursor

def equal(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def compare(a,b):
    torch.set_num_threads(2)
    a=torch.load(a,map_location='cpu',weights_only=True,mmap=True);b=torch.load(b,map_location='cpu',weights_only=True,mmap=True)
    fields=('config','context','chars','merges','attention53','state','optimizer','rng')
    result={k:equal(a[k],b[k]) for k in fields}
    result['cursor']=a['train68']['next_step']==b['train68']['next_step']
    result['records']=equal(a['train68']['records'],b['train68']['records'])
    result['manifest']=equal(a['train68']['manifest'],b['train68']['manifest'])
    if not all(result.values()):raise AssertionError(result)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',type=Path);p.add_argument('continuous',type=Path);a=p.parse_args();print(json.dumps(compare(a.split,a.continuous),indent=2))
