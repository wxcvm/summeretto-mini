import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from cache14 import forward_cached, cache_bytes
from cache15 import forward_int8, storage_bytes, quantize, dequantize

class Int8Tests(unittest.TestCase):
    def test_quantization_bound(self):
        x=torch.randn(2,1,8,16)
        q,s=quantize(x)
        self.assertEqual(q.dtype,torch.int8)
        self.assertTrue(torch.all((x-dequantize((q,s),x.dtype)).abs()<=s/2+1e-6))
        self.assertTrue(torch.equal(dequantize(quantize(torch.zeros_like(x)),x.dtype),torch.zeros_like(x)))
    def test_incremental_storage(self):
        torch.manual_seed(15)
        m=MiniMoE(Config(2,64,4,1,48,259,8,2),64).eval()
        ids=torch.randint(0,259,(1,32))
        _,a=forward_int8(m,ids[:,:16]); z,b=forward_int8(m,ids[:,16:],a)
        f,c=forward_cached(m,ids)
        self.assertLess((z-f[:,16:]).abs().max().item(),.05)
        self.assertLess(storage_bytes(b),cache_bytes(c))
        for x,y in zip(a,b):
            for (q,s),(r,t) in zip(x,y):
                self.assertTrue(torch.equal(q,r[...,:16,:]))
                self.assertTrue(torch.equal(s,t[...,:16,:]))
    def test_nonfinite(self):
        with self.assertRaises(ValueError): quantize(torch.tensor([float('nan')]))
