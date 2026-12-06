import unittest
import torch
from budget11 import Config
from moe12 import Attention
from train48 import pooled_attention,pair_budget

class PooledTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(48);self.a=Attention(Config(1,32,4,2,48,259))
    def test_single_block(self):
        x=torch.randn(2,23,32);torch.testing.assert_close(self.a(x),pooled_attention(self.a,x,32),atol=2e-6,rtol=2e-5)
    def test_causal_partial(self):
        x=torch.randn(2,23,32);y=x.clone();y[:,11:]+=100
        torch.testing.assert_close(pooled_attention(self.a,x,7)[:,:11],pooled_attention(self.a,y,7)[:,:11])
    def test_history_gradient(self):
        x=torch.randn(1,23,32,requires_grad=True);z=pooled_attention(self.a,x,7);z[:,-1].square().sum().backward();self.assertTrue(torch.isfinite(x.grad).all());self.assertGreater(x.grad[:,:7].abs().sum().item(),0)
    def test_budget(self):
        self.assertEqual(pair_budget(3,5),dict(dense=6,pooled=6));self.assertEqual(pair_budget(8,4),dict(dense=36,pooled=24))
        with self.assertRaises(ValueError):pair_budget(0,4)
