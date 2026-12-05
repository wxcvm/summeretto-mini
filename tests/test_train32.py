import unittest
import torch
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid
from train32 import split, hint, digits_only
from train30 import pair_split

class LengthTests(unittest.TestCase):
    def test_holdout(self):
        train,held=split();self.assertEqual(len(set(held)),16);self.assertFalse(set(held)&set(train+pair_split()[1]))
    def test_hint(self):
        self.assertEqual(hint('q',True),'2|q');self.assertEqual(hint('q',False),'q')
    def test_digit_diagnostic(self):
        t=UnicodeHybrid([],[]);m=MiniMoE(Config(1,32,4,2,48,t.vocab),48)
        r=digits_only(m,t,[('a','12'),('b','23')]);self.assertEqual(r['n'],2);self.assertLessEqual(r['exact'],r['first'])
        with self.assertRaises(ValueError):digits_only(m,t,[('a','1')])
