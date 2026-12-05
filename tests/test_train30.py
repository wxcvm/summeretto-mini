import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from train27 import widen, fresh_pairs
from train28 import splits
from train29 import pair_split as previous
from train30 import pair_split

class ScaleTests(unittest.TestCase):
    def test_holdout(self):
        train,held=pair_split()
        self.assertEqual(len(set(held)),16)
        self.assertFalse(set(held)&set(train+fresh_pairs()[1]+splits()[1]+previous()[1]))
    def test_million_scale(self):
        c=Config(4,64,4,1,160,312,8,2)
        m=MiniMoE(c,48).eval();n,d=widen(m,c,1664);n.eval()
        self.assertGreater(sum(p.numel() for p in n.parameters()),10_000_000)
        self.assertEqual(sum(p.numel() for p in n.parameters()),d.budget()['total_params'])
        with torch.no_grad():
            x=torch.randint(0,312,(1,12));torch.testing.assert_close(m(x)[0],n(x)[0],atol=2e-6,rtol=2e-5)
