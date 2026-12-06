import unittest
import torch
from model import UnicodeHybrid
from train51 import batch,assess
from budget11 import Config
from moe12 import MiniMoE
class BalancedTests(unittest.TestCase):
    def test_counterfactual(self):
        t=UnicodeHybrid([],[])
        for held in (False,True):
            x,y=batch(t,128,51,held);self.assertEqual(x.shape,(10,128));self.assertEqual(set(y.tolist()),{t.encode(str(i))[0] for i in range(10)})
            diff=(x!=x[0]).any(0);self.assertEqual(int(diff.sum()),1);self.assertTrue(torch.equal(x[:,diff].flatten(),y))
    def test_templates(self):
        t=UnicodeHybrid([],[]);x,y=batch(t,128,51);q,r=batch(t,128,51,True);self.assertTrue(torch.equal(y,r));self.assertFalse(torch.equal(x,q));self.assertTrue(torch.equal(x,batch(t,128,51)[0]));self.assertFalse(torch.equal(x,batch(t,128,52)[0]))
        with self.assertRaises(ValueError):batch(t,1,51)
