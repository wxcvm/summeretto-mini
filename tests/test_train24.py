import unittest
from train24 import tasks,row
from model import UnicodeHybrid

class Train24Tests(unittest.TestCase):
    def test_split(self):
        self.assertEqual([len(tasks(s)) for s in ('train','test','paraphrase')],[120,60,30])
        def pairs(s):return {tuple(int(c) for c in q if c.isascii() and c.isdigit()) for q,_ in tasks(s)}
        self.assertFalse(pairs('train') & pairs('test'))
        self.assertEqual(pairs('test'),pairs('paraphrase'))
    def test_labels(self):
        for s in ('train','test','paraphrase'):
            for q,a in tasks(s):self.assertEqual(int(a),max(int(c) for c in q if c.isascii() and c.isdigit()))
    def test_mask(self):
        t=UnicodeHybrid([],[]);x,y=row(t,'比较1和2','2')
        self.assertEqual(y[-2:].tolist(),t.encode('2',eos=True));self.assertTrue((y[:-2]==-100).all());self.assertEqual(len(x),len(y))
