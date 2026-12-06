import unittest
from train59 import recipe
class RehearsalTests(unittest.TestCase):
    def test_matched_domains(self):
        a=[recipe(i,False) for i in range(20)];b=[recipe(i,True) for i in range(20)]
        self.assertEqual([x[0] for x in a],[x[0] for x in b]);self.assertEqual(sum(x!=y for x,y in zip(a,b)),2)
        self.assertEqual([n for d,n in b if d=='recall'],[128,2048,128,2048]);self.assertEqual(sum(d=='addition' for d,n in b),12)
