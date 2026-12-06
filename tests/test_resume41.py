import unittest,tempfile
from pathlib import Path
from dataclasses import asdict
import torch
from budget11 import Config
from moe12 import MiniMoE
from resume41 import restore,atomic,update
class Resume41Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(41);self.c=Config(1,32,4,2,48,259,4,2);self.m=MiniMoE(self.c,16);self.ck=dict(config=asdict(self.c),context=16,chars=[],merges=[],state=self.m.state_dict())
    def test_unknown_optimizer(self):
        with self.assertRaises(ValueError):restore(dict(self.ck,optimizer={}),16,.0001,{})
    def test_manifest_mismatch(self):
        with self.assertRaises(ValueError):restore(dict(self.ck,resume41={'manifest':{'a':1},'step':1}),16,.0001,{'a':2})
    def test_resume(self):
        m,o,_=restore(self.ck,16,.0001,{});data=[torch.randint(0,259,(17,)) for _ in range(3)];update(m,o,data,41,0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'resume.pt';atomic(p,dict(self.ck,state=m.state_dict(),optimizer=o.state_dict(),rng=torch.get_rng_state(),resume41=dict(step=1,manifest={})))
            n,q,step=restore(torch.load(p,weights_only=True,mmap=True),16,.0001,{})
            self.assertEqual(step,1);self.assertIs(n.emb.weight,n.head.weight);self.assertEqual(update(m,o,data,41,1),update(n,q,data,41,1))
            for a,b in zip(m.parameters(),n.parameters()):self.assertTrue(torch.equal(a,b))
            self.assertEqual(list(Path(d).iterdir()),[p])
