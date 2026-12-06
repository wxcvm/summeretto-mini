import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from train63 import deepen
class DepthTests(unittest.TestCase):
    def test_identity_and_gradient(self):
        torch.set_num_threads(2);torch.manual_seed(63)
        c=Config(2,32,4,2,48,259,4,2);m=MiniMoE(c,64);g,d=deepen(m,c,2)
        x=torch.randint(0,259,(2,23));torch.testing.assert_close(m(x)[0],g(x)[0],atol=2e-6,rtol=2e-5)
        self.assertEqual(sum(p.numel() for p in g.parameters()),d.budget()['total_params'])
        self.assertIs(g.emb.weight,g.head.weight);g(x)[0].square().mean().backward();self.assertGreater(g.layers[2].attn.o.weight.grad.abs().sum().item(),0)
    def test_invalid(self):
        c=Config(1,32,4,2,48,259);m=MiniMoE(c,32)
        with self.assertRaises(ValueError):deepen(m,c,0)
