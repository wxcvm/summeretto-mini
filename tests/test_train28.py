import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid
from train28 import splits, question, candidate_scores

class RankingTests(unittest.TestCase):
    def test_split(self):
        train, held = splits()
        self.assertEqual(len(set(held)),32)
        self.assertFalse(set(train)&set(held))
    def test_answers(self):
        for a,b in ((12,34),(34,12)):
            self.assertEqual(question(a,b)[1:],('34','12'))
            self.assertEqual(question(a,b,True)[1:],('12','34'))
    def test_score_swap(self):
        t=UnicodeHybrid([],[]);m=MiniMoE(Config(1,32,4,2,48,t.vocab),48).eval()
        q,a,b=question(12,34)
        s,_,n=candidate_scores(m,t,[(q,a,b),(q,b,a)])
        torch.testing.assert_close(s[0],s[1].flip(0))
        self.assertTrue((n==3).all())
        self.assertTrue(torch.isfinite(s).all())
