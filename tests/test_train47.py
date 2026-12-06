import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE,Attention
from train47 import chunked_attention,compare

class ChunkTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(47)
    def test_nondivisible(self):
        a=Attention(Config(1,32,4,2,48,259));x=torch.randn(2,23,32)
        for n in (1,7,32):torch.testing.assert_close(a(x),chunked_attention(a,x,n),atol=2e-6,rtol=2e-5)
    def test_causality(self):
        a=Attention(Config(1,32,4,2,48,259));x=torch.randn(1,23,32);y=x.clone();y[:,12:]+=20
        torch.testing.assert_close(chunked_attention(a,x,7)[:,:12],chunked_attention(a,y,7)[:,:12])
        with self.assertRaises(ValueError):chunked_attention(a,x,0)
    def test_gradients(self):
        m=MiniMoE(Config(2,32,4,2,48,259,4,2),32);r=compare(m,torch.randint(0,259,(1,23)),7);self.assertLess(r['max_gradient_error'],2e-5)
