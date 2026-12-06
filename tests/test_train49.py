import unittest
import torch
from budget11 import Config
from moe12 import Attention,MiniMoE
from train49 import spans,dyadic_attention,budget,restore_architecture
class DyadicTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(49);self.a=Attention(Config(1,32,4,2,48,259))
    def test_partition(self):
        lo,hi=spans(129)
        for i,(a,b) in enumerate(zip(lo,hi)):
            ranges=[j for l,r in zip(a.tolist(),b.tolist()) for j in range(l,r)]
            self.assertEqual(sorted(ranges),list(range(i)));self.assertLessEqual(len(a),8)
    def test_single_block(self):
        x=torch.randn(2,23,32);torch.testing.assert_close(self.a(x),dyadic_attention(self.a,x,32),atol=2e-6,rtol=2e-5)
    def test_causality(self):
        x=torch.randn(2,37,32);y=x.clone();y[:,25:]+=100
        torch.testing.assert_close(dyadic_attention(self.a,x,7)[:,:25],dyadic_attention(self.a,y,7)[:,:25])
    def test_history_gradient(self):
        x=torch.randn(1,37,32,requires_grad=True);dyadic_attention(self.a,x,7)[:,-1].square().sum().backward();self.assertTrue(torch.isfinite(x.grad).all());self.assertGreater(x.grad[:,:7].abs().sum().item(),0)
    def test_loader(self):
        m=MiniMoE(Config(1,32,4,2,48,259),32);x=torch.randn(1,23,32)
        with self.assertRaises(ValueError):restore_architecture(m,{})
        a=dyadic_attention(m.layers[0].attn,x,7);restore_architecture(m,{'attention49':{'kind':'dyadic-causal','block':7}});torch.testing.assert_close(a,m.layers[0].attn(x))
    def test_budget(self):
        b=budget(65536,128);self.assertLess(b['dyadic'],b['pooled']);self.assertEqual(b['max_summary_slots'],9);self.assertEqual(budget(3,5)['dyadic'],6)
    def test_expert_rematerialization(self):
        from train49 import remat_experts
        from train45 import last
        from train46 import remat_last
        m=MiniMoE(Config(2,32,4,2,48,259,4,2),32);x=torch.randint(0,259,(1,23))
        z,a=last(m,x);(z.square().mean()+a*.05).backward();grads={k:p.grad.clone() for k,p in m.named_parameters() if p.grad is not None};m.zero_grad(set_to_none=True)
        remat_experts(m,5);q,b=remat_last(m,x);(q.square().mean()+b*.05).backward()
        torch.testing.assert_close(z,q,atol=2e-6,rtol=2e-5);torch.testing.assert_close(a,b)
        for k,p in m.named_parameters():
            if k in grads:torch.testing.assert_close(grads[k],p.grad,atol=2e-6,rtol=2e-5)
