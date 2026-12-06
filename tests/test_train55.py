import unittest
from train55 import SCHEDULE,SEED
from train51 import batch
from model import UnicodeHybrid
class Sprint55Tests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(sum(SCHEDULE)*10,32000)
    def test_eval_balance(self):
        t=UnicodeHybrid([],[])
        for held in (False,True):
            x,y=batch(t,2048,55991,held);self.assertEqual(x.shape,(10,2048));self.assertEqual(len(y.unique()),10)
