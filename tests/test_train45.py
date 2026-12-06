import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid
from train45 import example,last

class RecallTests(unittest.TestCase):
    def test_cases(self):
        t=UnicodeHybrid([],[])
        for held in (False,True):
            for n in (128,1024,8192):
                x,y=example(t,n,3,45,held)
                self.assertEqual(len(x),n);self.assertEqual(y,t.encode('3')[0])
                self.assertEqual((x,y),example(t,n,3,45,held))
        with self.assertRaises(ValueError):example(t,1,3,45)
    def test_last_matches_full(self):
        torch.manual_seed(45);m=MiniMoE(Config(1,32,4,2,48,259,4,2),32).eval();x=torch.randint(0,259,(2,16))
        z,a,_=m(x);q,b=last(m,x)
        torch.testing.assert_close(z[:,-1],q,atol=2e-6,rtol=2e-5);torch.testing.assert_close(a,b)
    def test_gradient(self):
        m=MiniMoE(Config(1,32,4,2,48,259,4,2),32);x=torch.randint(0,259,(1,16));z,a=last(m,x);(z.square().mean()+a*.05).backward();self.assertTrue(torch.isfinite(m.emb.weight.grad).all());self.assertGreater(m.emb.weight.grad.abs().sum().item(),0)
