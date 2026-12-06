import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from train46 import remat_last,probe

class RematTests(unittest.TestCase):
    def test_equivalence(self):
        torch.set_num_threads(2);torch.manual_seed(46)
        m=MiniMoE(Config(2,32,4,2,48,259,4,2),32)
        r=probe(m,torch.randint(0,259,(1,24)))
        self.assertLessEqual(r['max_logit_error'],1e-6)
        self.assertLessEqual(r['max_gradient_error'],1e-6)
        self.assertLess(r['remat_saved_bytes'],r['plain_saved_bytes'])
    def test_length_guard(self):
        m=MiniMoE(Config(1,32,4,2,48,259),16)
        with self.assertRaises(ValueError):remat_last(m,torch.zeros(1,17,dtype=torch.long))
