import tempfile, unittest
from dataclasses import asdict
from pathlib import Path
import torch
from budget11 import Config
from moe12 import MiniMoE
from resume38 import update, restore, save_atomic, LR

class ResumeTests(unittest.TestCase):
    def test_exact_continuation(self):
        torch.manual_seed(38)
        c=Config(1,32,4,2,48,259,4,2);m=MiniMoE(c,16)
        opt=torch.optim.AdamW(m.parameters(),lr=LR,foreach=False)
        data={k:torch.randint(0,c.vocab,(5,17)) for k in ('code','docs')}
        update(m,opt,data,0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'resume.pt'
            save_atomic(p,dict(config=asdict(c),context=16,state=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),resume38={'step':1}))
            self.assertFalse(p.with_name('resume.pt.tmp').exists())
            n,o=restore(torch.load(p,weights_only=True,mmap=True))
            self.assertIs(n.emb.weight,n.head.weight)
            a=update(m,opt,data,1);b=update(n,o,data,1)
            self.assertEqual(a,b)
            for x,y in zip(m.parameters(),n.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)
    def test_legacy_import(self):
        c=Config(1,32,4,2,48,259);m=MiniMoE(c,16)
        n,o=restore(dict(config=asdict(c),context=16,state=m.state_dict()))
        self.assertIs(n.emb.weight,n.head.weight);self.assertEqual(len(o.state),0)
