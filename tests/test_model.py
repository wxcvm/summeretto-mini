import unittest
import torch
from model import Dense, UnicodeHybrid

class SmokeTest(unittest.TestCase):
    def test_roundtrip_and_shape(self):
        t = UnicodeHybrid(['你', '好'], [])
        s = '你好，Hello!'
        self.assertEqual(t.decode(t.encode(s)), s)
        m = Dense(t.vocab, width=32, context=32, layers=2).eval()
        x = torch.tensor([t.encode(s,bos=True)])
        with torch.no_grad():
            self.assertEqual(m(x).shape, (1,x.shape[1],t.vocab))
    def test_causal(self):
        torch.manual_seed(1)
        m = Dense(32, width=32, context=8,layers=2).eval()
        with torch.no_grad():
            a=m(torch.tensor([[1,3,4,5]]));b=m(torch.tensor([[1,3,7,8]]))
        torch.testing.assert_close(a[:,:2],b[:,:2])
