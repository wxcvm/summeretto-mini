import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from train50 import recent_attention
from train56 import install,attention,restore
from dataclasses import asdict
class WeightedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(56);self.c=Config(1,32,4,2,48,259,4,2);self.m=MiniMoE(self.c,64)
    def test_zero_equivalence(self):
        a=self.m.layers[0].attn;x=torch.randn(2,39,32);z=recent_attention(a,x,7);install(self.m,7,True);torch.testing.assert_close(z,a(x),atol=2e-6,rtol=2e-5)
    def test_gradient_and_causality(self):
        p=install(self.m,7,True)[0];a=self.m.layers[0].attn;x=torch.randn(2,39,32);a(x)[:,-1].square().sum().backward();self.assertGreater(p.grad.abs().sum().item(),0)
        with torch.no_grad():p.normal_();y=x.clone();y[:,23:]+=10;torch.testing.assert_close(a(x)[:,:23],a(y)[:,:23],atol=2e-6,rtol=2e-5)
    def test_restore(self):
        install(self.m,7,True);ck=dict(config=asdict(self.c),context=64,chars=[],merges=[],state=self.m.state_dict(),attention56=dict(kind='weighted-dyadic',block=7,learn=True));m,o,t=restore(ck);x=torch.randint(0,259,(1,39));torch.testing.assert_close(m(x)[0],self.m(x)[0]);self.assertIs(m.emb.weight,m.head.weight)
