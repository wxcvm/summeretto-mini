import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from cache14 import forward_cached, cache_bytes
from cache16 import forward_mixed, storage_bytes

class MixedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(16)
        self.m=MiniMoE(Config(2,64,4,1,48,259,8,2),64).eval()
        self.ids=torch.randint(0,259,(1,32))
    def test_exact_fp32(self):
        a,c=forward_cached(self.m,self.ids[:,:16]); b,_=forward_cached(self.m,self.ids[:,16:],c)
        x,d=forward_mixed(self.m,self.ids[:,:16],modes=('fp32','fp32')); y,_=forward_mixed(self.m,self.ids[:,16:],d,modes=('fp32','fp32'))
        torch.testing.assert_close(a,x); torch.testing.assert_close(b,y)
    def test_storage_and_prefix(self):
        _,a=forward_mixed(self.m,self.ids[:,:16]); z,b=forward_mixed(self.m,self.ids[:,16:],a)
        f,c=forward_cached(self.m,self.ids)
        self.assertTrue(torch.isfinite(z).all())
        self.assertEqual(storage_bytes(b), int(cache_bytes(c)*.40625))
        for l,r in zip(a.layers,b.layers):
            for p,q in zip(l,r):
                for u,v in zip(p,q): self.assertTrue(torch.equal(u,v[...,:16,:]))
    def test_reject_mode_change(self):
        _,a=forward_mixed(self.m,self.ids[:,:16]); 
        with self.assertRaises(ValueError): forward_mixed(self.m,self.ids[:,16:],a,('int8','int8'))
