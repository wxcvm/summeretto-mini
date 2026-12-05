import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from train27 import widen, fresh_pairs

class WidenTests(unittest.TestCase):
    def test_preservation(self):
        c=Config(2,32,4,2,48,259,4,2);m=MiniMoE(c,48).eval();n,d=widen(m,c,96);n.eval()
        x=torch.randint(0,c.vocab,(2,17))
        with torch.no_grad():torch.testing.assert_close(m(x)[0],n(x)[0],atol=2e-6,rtol=2e-5)
        self.assertEqual(sum(p.numel() for p in n.parameters()),d.budget()['total_params'])
        self.assertIs(n.emb.weight,n.head.weight)
    def test_split(self):
        a,b=fresh_pairs();self.assertFalse(set(a)&set(b));self.assertEqual(len(b),64)
    def test_invalid(self):
        c=Config(1,32,4,2,48,259);m=MiniMoE(c)
        with self.assertRaises(ValueError):widen(m,c,48)
