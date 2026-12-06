import unittest
import torch
from moe12 import MiniMoE
from budget11 import Config
from train60 import freeze_nonexperts
class FreezeTests(unittest.TestCase):
    def test_frozen_update(self):
        torch.manual_seed(60);torch.set_num_threads(2)
        m=MiniMoE(Config(1,32,4,2,48,259,4,2),32)
        opt=torch.optim.AdamW(m.parameters(),lr=.01)
        x=torch.randint(0,259,(2,16));m(x)[0].square().mean().backward();opt.step();opt.zero_grad(set_to_none=True)
        frozen=freeze_nonexperts(m);expert={n:p.detach().clone() for n,p in m.named_parameters() if p.requires_grad}
        self.assertTrue(frozen);self.assertTrue(expert)
        m(x)[0].square().mean().backward();opt.step()
        self.assertTrue(all(torch.equal(p,frozen[n]) for n,p in m.named_parameters() if n in frozen))
        self.assertTrue(any(not torch.equal(p,expert[n]) for n,p in m.named_parameters() if n in expert))
