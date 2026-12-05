import random
import unittest
from retrieval18 import examples

class RecallTests(unittest.TestCase):
    def test_targets_match_lookup(self):
        for n in (4, 16, 128):
            x, y, choices = examples(random.Random(1800+n), 8, n)
            self.assertEqual(tuple(x.shape), (8, 2*n+2))
            for row, target, options in zip(x.tolist(), y.tolist(), choices.tolist()):
                mapping = dict(zip(row[:-2:2], row[1:-2:2]))
                self.assertEqual(len(mapping), n)
                self.assertEqual(row[-2], 3)
                self.assertEqual(mapping[row[-1]], target)
                self.assertEqual(list(mapping.values()), options)
    def test_invalid_size(self):
        with self.assertRaises(ValueError): examples(random.Random(1), 1, 129)
