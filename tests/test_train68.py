import unittest
import torch
from train68 import check_cursor,sample
from compare68 import equal
from model import UnicodeHybrid
class ResumeTests(unittest.TestCase):
    def test_cursor(self):
        spec={'v':1};self.assertEqual(check_cursor({},spec),(0,[]));ck={'train68':{'manifest':spec,'next_step':2,'records':[{'step':1},{'step':2}]}}
        self.assertEqual(check_cursor(ck,spec)[0],2)
        with self.assertRaises(ValueError):check_cursor(ck,{'v':2})
        ck['train68']['next_step']=3
        with self.assertRaises(ValueError):check_cursor(ck,spec)
    def test_determinism(self):
        t=UnicodeHybrid([],[]);pool=['abc','def'];zh=['一','二','三','四']
        for i in range(12):
            self.assertTrue(equal(sample(t,pool,zh,i),sample(t,pool,zh,i)))
        self.assertFalse(equal(torch.tensor([1]),torch.tensor([2])))
