import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from cache14 import forward_cached, cache_bytes


class CacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1414)
        self.model = MiniMoE(Config(2,64,4,1,48,259,8,2),64).eval()
        self.ids = torch.randint(0,259,(2,37))

    def test_prefill(self):
        with torch.no_grad():
            full=self.model(self.ids)[0]
        z,c=forward_cached(self.model,self.ids)
        torch.testing.assert_close(z,full,atol=2e-5,rtol=2e-5)
        self.assertEqual(cache_bytes(c),2*2*2*1*16*37*4)

    def test_chunked(self):
        full,c=forward_cached(self.model,self.ids)
        cache=None; chunks=[]
        for x in self.ids.split([5,1,12,19],dim=1):
            z,cache=forward_cached(self.model,x,cache); chunks.append(z)
        torch.testing.assert_close(torch.cat(chunks,1),full,atol=2e-5,rtol=2e-5)
        for a,b in zip(c,cache):
            for x,y in zip(a,b): torch.testing.assert_close(x,y,atol=2e-5,rtol=2e-5)

    def test_single_token(self):
        full,_=forward_cached(self.model,self.ids)
        c=None; out=[]
        for x in self.ids.split(1,dim=1):
            z,c=forward_cached(self.model,x,c);out.append(z)
        torch.testing.assert_close(torch.cat(out,1),full,atol=2e-5,rtol=2e-5)

    def test_context_limit(self):
        _,c=forward_cached(self.model,self.ids)
        with self.assertRaises(ValueError): forward_cached(self.model,self.ids,c)

    def test_wrong_batch(self):
        _,c=forward_cached(self.model,self.ids)
        with self.assertRaises(ValueError): forward_cached(self.model,self.ids[:1,:1],c)

    def test_bad_layer_count(self):
        _,c=forward_cached(self.model,self.ids)
        with self.assertRaises(ValueError): forward_cached(self.model,self.ids[:,:1],c[:1])

    def test_training_rejected(self):
        with self.assertRaises(ValueError): forward_cached(self.model.train(),self.ids)

    def test_dense_path(self):
        m=MiniMoE(Config(2,64,4,1,48,259),64).eval()
        full,_=forward_cached(m,self.ids)
        a,c=forward_cached(m,self.ids[:,:13]);b,_=forward_cached(m,self.ids[:,13:],c)
        torch.testing.assert_close(torch.cat((a,b),1),full,atol=2e-5,rtol=2e-5)
