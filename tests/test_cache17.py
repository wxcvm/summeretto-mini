import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from cache14 import forward_cached, cache_bytes
from cache17 import forward_paged

class PagedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1717)
        self.m=MiniMoE(Config(2,64,4,1,48,259,8,2),64).eval()
        self.ids=torch.randint(0,259,(2,37))
    def test_cross_page_chunks(self):
        ref,c=forward_cached(self.m,self.ids)
        p=None;out=[]
        for x in self.ids.split([3,17,1,16],dim=1):
            z,p=forward_paged(self.m,x,p,8);out.append(z)
        torch.testing.assert_close(torch.cat(out,1),ref,atol=2e-5,rtol=2e-5)
        self.assertEqual(p.length,37)
        self.assertEqual(p.allocated_bytes(),cache_bytes(c)*40//37)
    def test_stable_pages(self):
        _,p=forward_paged(self.m,self.ids[:,:9],page_size=8)
        ptr=p.layers[0][0][0].data_ptr(); old=p.layers[0][0][0].clone()
        _,p=forward_paged(self.m,self.ids[:,9:],p,8)
        self.assertEqual(ptr,p.layers[0][0][0].data_ptr())
        self.assertTrue(torch.equal(old,p.layers[0][0][0]))
    def test_rejections(self):
        _,p=forward_paged(self.m,self.ids,page_size=8)
        with self.assertRaises(ValueError): forward_paged(self.m,self.ids,p,8)
        with self.assertRaises(ValueError): forward_paged(self.m,self.ids[:1,:1],p,8)
        with self.assertRaises(ValueError): forward_paged(self.m,self.ids[:,:1],p,16)
        with self.assertRaises(ValueError): forward_paged(self.m,self.ids,page_size=0)
    def test_dense_single_token(self):
        m=MiniMoE(Config(1,32,4,2,48,259),64).eval()
        ids=self.ids[:,:17]; ref,_=forward_cached(m,ids);p=None;out=[]
        for x in ids.split(1,dim=1):
            z,p=forward_paged(m,x,p,4);out.append(z)
        torch.testing.assert_close(torch.cat(out,1),ref,atol=2e-5,rtol=2e-5)
