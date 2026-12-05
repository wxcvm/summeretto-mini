import random, unittest
import torch
from recall19 import sample, Pointer, evaluate

class PointerTests(unittest.TestCase):
    def test_labels_and_disjoint_keys(self):
        x,j=sample(random.Random(1),16,8,range(100,132))
        self.assertTrue((x[:,:-2:2]>=100).all())
        self.assertTrue(torch.equal(x[:,:-2:2].gather(1,j[:,None]).squeeze(1),x[:,-1]))
    def test_prediction_is_copied(self):
        x,_=sample(random.Random(2),8,16)
        y=Pointer().predict(x)
        self.assertTrue((y[:,None]==x[:,1:-2:2]).any(1).all())
    def test_tied_counts(self):
        self.assertEqual(sum(p.numel() for p in Pointer(True).parameters()),132*32)
        self.assertEqual(sum(p.numel() for p in Pointer(False).parameters()),264*32)
    def test_symbolic_oracle(self):
        self.assertTrue(all(r['symbolic']==r['n'] for r in evaluate(Pointer(),1999).values()))
