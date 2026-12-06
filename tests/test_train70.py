import unittest
import torch
from model import UnicodeHybrid
from train70 import sample
class ConsolidationTests(unittest.TestCase):
    def test_recipe(self):
        t=UnicodeHybrid([],[]);pool=['return x','value = 1'];zh=['甲','乙','丙','丁']
        for i,d in enumerate(('source','zh','source','recall')*2):
            a,x,y=sample(t,pool,zh,i);b,p,q=sample(t,pool,zh,i);self.assertEqual(a,d);self.assertEqual(a,b);self.assertTrue(torch.equal(x,p));self.assertTrue(torch.equal(y,q))
            if d=='recall':self.assertEqual(x.shape,(10,128));self.assertEqual(y.unique().numel(),10)
            else:self.assertEqual(x.shape,y.shape)
