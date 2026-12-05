import unittest
from pretrain33 import TEST
from pretrain34 import check, TRAIN34, TEST34

class CodeProbeTests(unittest.TestCase):
    def test_expressions(self):
        self.assertEqual(check('x*2',lambda x:2*x),(True,True))
        self.assertEqual(check('x+2',lambda x:2*x),(True,False))
    def test_reject(self):
        for s in ('x**100','x.real','print(x)','[x]','y','1000','1;2'):
            self.assertEqual(check(s,lambda x:x),(False,False))
    def test_holdout(self):
        self.assertFalse(set(TEST34)&set(TRAIN34+TEST))
