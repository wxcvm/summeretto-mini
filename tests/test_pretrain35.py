import unittest
from pretrain35 import expression_cases
from pretrain34 import check

class ExpressionTests(unittest.TestCase):
    def test_disjoint_coefficients(self):
        self.assertFalse({r[2] for r in expression_cases()} & {r[2] for r in expression_cases(True)})
    def test_labels(self):
        for q,a,n,op in list(expression_cases())+list(expression_cases(True)):
            oracle={'*':lambda x:x*n,'+':lambda x:x+n,'-':lambda x:x-n}[op]
            self.assertEqual(check(a,oracle),(True,True))
