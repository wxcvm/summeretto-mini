import unittest
import torch
from torch.nn import functional as F
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid
from train24 import score
from train31 import diagnostic, weighted_loss

class DiagnosticTests(unittest.TestCase):
    def test_mask_and_weight(self):
        torch.manual_seed(31)
        z=torch.randn(1,3,8); y=torch.tensor([[-100,4,2]])
        ref=F.cross_entropy(z[0,1:],y[0,1:],reduction='none')
        torch.testing.assert_close(weighted_loss(z,y,.5),(ref[0]+.5*ref[1])/1.5)
        torch.testing.assert_close(weighted_loss(z,y,1.),ref.mean())
        with self.assertRaises(ValueError): weighted_loss(z,y,0)
        with self.assertRaises(ValueError): weighted_loss(z,torch.full_like(y,-100))
    def test_batched_exact_matches_scalar(self):
        torch.manual_seed(32)
        t=UnicodeHybrid([],[]);m=MiniMoE(Config(1,32,4,2,48,t.vocab),48).eval()
        data=[('a','12'),('b','23'),('longer','4'),('longer','8')]
        a=diagnostic(m,t,data);b=score(m,t,data)
        self.assertEqual({k:a[k] for k in b},b)
