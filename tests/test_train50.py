import unittest
import torch
from budget11 import Config
from moe12 import Attention,MiniMoE
from model import UnicodeHybrid
from train50 import recent_attention,selected,sequence,restore
class RecentTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(50);self.c=Config(1,32,4,2,48,259);self.a=Attention(self.c)
    def test_two_blocks_exact(self):
        x=torch.randn(2,23,32);torch.testing.assert_close(self.a(x),recent_attention(self.a,x,12),atol=2e-6,rtol=2e-5)
    def test_causality(self):
        x=torch.randn(2,37,32);y=x.clone();y[:,25:]+=100;torch.testing.assert_close(recent_attention(self.a,x,7)[:,:25],recent_attention(self.a,y,7)[:,:25])
    def test_history_gradient(self):
        x=torch.randn(1,37,32,requires_grad=True);recent_attention(self.a,x,7)[:,-1].square().sum().backward();self.assertTrue(torch.isfinite(x.grad).all());self.assertGreater(x.grad[:,:7].abs().sum().item(),0)
    def test_selected(self):
        m=MiniMoE(self.c,32);x=torch.randint(0,259,(2,23));p=torch.tensor([0,7,22]);z,a,_=m(x);q,b=selected(m,x,p,True);torch.testing.assert_close(z[:,p],q,atol=2e-6,rtol=2e-5);torch.testing.assert_close(a,b);q.sum().backward();self.assertTrue(torch.isfinite(m.emb.weight.grad).all())
    def test_sequence(self):
        t=UnicodeHybrid([],[]);x,p,y,labels=sequence(t,512,128,50);self.assertEqual(x.shape,(1,512));self.assertEqual(p.tolist(),[127,255,383,511]);self.assertEqual(y.tolist(),[[t.encode(str(i))[0] for i in labels]])
    def test_restore(self):
        m=MiniMoE(self.c,32);x=torch.randn(1,23,32);a=recent_attention(m.layers[0].attn,x,7);restore(m,{'attention50':{'kind':'recent-dyadic','block':7}});torch.testing.assert_close(a,m.layers[0].attn(x))
        with self.assertRaises(ValueError):restore(m,{'attention50':{'kind':'wrong','block':7}})
