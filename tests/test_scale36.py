import unittest
from scale36 import designs, meta_budget, PLAN100, TRAIN36, TEST36

class BalanceTests(unittest.TestCase):
    def test_budget(self):
        a,b=[meta_budget(c) for c in designs(312).values()]
        self.assertLess(abs(a['total_params']-b['total_params'])/a['total_params'],.05)
        self.assertGreater(b['config']['width'],a['config']['width'])
    def test_hundred_million_meta(self):
        n=meta_budget(PLAN100)['meta_params']
        self.assertTrue(90_000_000<n<120_000_000)
    def test_split(self):
        self.assertFalse(set(TRAIN36)&set(TEST36))
