import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from train26 import grow

class GrowthTests(unittest.TestCase):
    def test_identity_and_parameter_count(self):
        c=Config(2,32,4,2,48,259,4,2);m=MiniMoE(c,48).eval();n,d=grow(m,c);n.eval()
        x=torch.randint(0,c.vocab,(2,17))
        with torch.no_grad():torch.testing.assert_close(m(x)[0],n(x)[0],rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in n.parameters()),d.budget()['total_params'])
        self.assertIs(n.emb.weight,n.head.weight)
    def test_new_layers_trainable(self):
        c=Config(1,32,4,2,48,259,4,2);m=MiniMoE(c);n,_=grow(m,c,1)
        n(torch.randint(0,c.vocab,(2,17)))[0].square().mean().backward()
        self.assertGreater(n.layers[-1].attn.o.weight.grad.abs().sum().item(),0)
    def test_invalid(self):
        c=Config(1,32,4,2,48,259);m=MiniMoE(c)
        with self.assertRaises(ValueError):grow(m,c,0)
