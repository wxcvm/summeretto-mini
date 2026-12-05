import unittest
from train29 import pair_split, numeral, question
from train27 import fresh_pairs
from train28 import splits


class CurriculumTests(unittest.TestCase):
    def test_new_holdout(self):
        train, held = pair_split()
        self.assertEqual(len(set(held)), 32)
        self.assertFalse(set(held) & set(train))
        self.assertFalse(set(held) & set(fresh_pairs()[1]+splits()[1]))

    def test_format(self):
        self.assertEqual(numeral(12, True), '1:2')
        self.assertEqual(numeral(12, False), '12')
        for a,b in ((12,34),(34,12)):
            for marked in (False,True):
                self.assertEqual(question(a,b,False,marked)[1], '34')
                self.assertEqual(question(a,b,True,marked)[1], '12')

    def test_reproducibility(self):
        self.assertEqual(pair_split(), pair_split())
