"""Independent checkpoint evaluation (no optimizer needed for inference)."""
import argparse,json
from pathlib import Path
import torch
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid
from train53 import restore
from train58 import fast_recent,recall,evaluate
from resume41 import digest

def run(path):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    ck=torch.load(path,weights_only=True,mmap=True,map_location='cpu');t=UnicodeHybrid(ck['chars'],ck['merges'])
    with torch.device('meta'):m=MiniMoE(Config(**ck['config']),ck['context'])
    m.load_state_dict(ck['state'],assign=True);m.head.weight=m.emb.weight;restore(m,ck);fast_recent(m,ck['attention53']['blocks']);m.eval()
    result=dict(sha256=digest(path),params=sum(p.numel() for p in m.parameters()),tied=m.head.weight is m.emb.weight,arithmetic=evaluate(m,t),recall=recall(m,t))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);a=p.parse_args();print(json.dumps(run(a.checkpoint),ensure_ascii=False,indent=2))
