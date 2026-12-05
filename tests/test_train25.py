import re
import unittest
from train25 import examples


class Train25Tests(unittest.TestCase):
    def test_disjoint_pairs(self):
        def pairs(group):
            return {tuple(sorted(map(int,re.findall(r'\d+',q)))) for q,_ in group}
        a,b=examples('train'),examples('test')
        for k in a:self.assertFalse(pairs(a[k]) & pairs(b[k]))
    def test_targets(self):
        for split in ('train','test'):
            for k,group in examples(split).items():
                for q,v in group:
                    nums=list(map(int,re.findall(r'\d+',q)))
                    self.assertEqual(int(v),(min if k.endswith('min') else max)(nums))
    def test_reproducible(self):
        self.assertEqual(examples('train'),examples('train'))
        self.assertEqual(sum(map(len,examples('test').values())),82)
