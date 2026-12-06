import unittest
import torch
from train61 import combine,dot
class ProjectionTests(unittest.TestCase):
    def test_conflict(self):
        a=[torch.tensor([-2.,1.]),None];b=[torch.tensor([1.,0.]),torch.tensor([1.])]
        c,s=combine(a,b,True);self.assertEqual(s['coefficient'],-1.);self.assertAlmostEqual(dot(c,b),1.)
        q,_=combine(a,b,False);self.assertEqual(dot(q,b),0.)
    def test_no_conflict(self):
        a=[torch.tensor([2.]),None];b=[torch.tensor([1.]),None];c,s=combine(a,b,True);self.assertEqual(s['coefficient'],0.);self.assertEqual(c[0].item(),1.5);self.assertIsNone(c[1])
