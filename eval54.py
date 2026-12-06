"""Evaluate one sequence length per invocation to bound runtime."""
import argparse,json
from pathlib import Path
import torch
from model import UnicodeHybrid
from train43 import migrate
from train53 import install
from train54 import assess,LENGTHS

def run(path,length,blocks=None):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges']);m,opt,c,_=migrate(ck,t,t,ck['context']);install(m,blocks or ck['attention53']['blocks']);del ck,opt
    return assess(m,t,(length,))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('length',type=int,choices=LENGTHS);p.add_argument('--blocks',nargs='+',type=int);a=p.parse_args();print(json.dumps(run(a.checkpoint,a.length,a.blocks)))
