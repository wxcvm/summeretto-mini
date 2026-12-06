import unittest
import torch
from train54 import chunks,SCHEDULE
class MicrobatchTests(unittest.TestCase):
    def test_partition(self):
        x=torch.arange(35).reshape(7,5);y=torch.arange(7);parts=list(chunks(x,y));self.assertEqual([len(b) for a,b in parts],[2,2,2,1]);self.assertTrue(torch.equal(torch.cat([a for a,b in parts]),x));self.assertTrue(torch.equal(torch.cat([b for a,b in parts]),y))
    def test_schedule(self):
        self.assertEqual(len(SCHEDULE),4);self.assertEqual(sum(SCHEDULE)*10,43520)
