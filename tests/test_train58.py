import unittest
import torch
from model import UnicodeHybrid
from budget11 import Config
from moe12 import MiniMoE
from train53 import install
from train58 import fast_recent,pairs,question,math_rows,evaluation_cases
class Sprint58Tests(unittest.TestCase):
    def test_pairs(self):
        for d in (1,2):self.assertFalse(set(pairs(True,d))&set(pairs(False,d)))
    def test_targets(self):
        t=UnicodeHybrid([],[]);ex=[question(2,3),question(91,99)];x,y=math_rows(t,ex)
        for i,(q,a) in enumerate(ex):self.assertEqual(y[i][y[i]!=-100].tolist(),t.encode(a,eos=True))
    def test_fast(self):
        torch.set_num_threads(2);torch.manual_seed(58);m=MiniMoE(Config(1,32,4,2,48,259),64).eval();install(m,[8]);xs=[torch.randint(0,259,(1,n)) for n in (7,16,21)];z=[m(x)[0] for x in xs];fast_recent(m,[8])
        for x,a in zip(xs,z):torch.testing.assert_close(a,m(x)[0],atol=2e-6,rtol=2e-5)
