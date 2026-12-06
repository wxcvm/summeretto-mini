import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from train50 import install as uniform,selected
from train53 import install,restore

class LayerwiseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(53);self.m=MiniMoE(Config(2,32,4,2,48,259,4,2),64).eval()
    def test_uniform_equivalence(self):
        x=torch.randint(0,259,(1,37));p=torch.tensor([36]);uniform(self.m,8);z,_=selected(self.m,x,p);install(self.m,[8,8]);q,_=selected(self.m,x,p);torch.testing.assert_close(z,q)
    def test_restore_and_causality(self):
        install(self.m,[7,16]);x=torch.randint(0,259,(1,37));y=x.clone();y[:,21:]=torch.randint(0,259,(1,16));p=torch.tensor([20]);z,_=selected(self.m,x,p);q,_=selected(self.m,y,p);torch.testing.assert_close(z,q)
        install(self.m,[4,4]);restore(self.m,{'attention53':{'kind':'layerwise-recent-dyadic','blocks':[7,16]}});q,_=selected(self.m,x,p);torch.testing.assert_close(z,q)
        with self.assertRaises(ValueError):install(self.m,[7])
        with self.assertRaises(ValueError):restore(self.m,{})
