import unittest
from model import UnicodeHybrid
from train44 import cases,TRAIN,HELD

class RecallTests(unittest.TestCase):
    def test_length_and_target(self):
        t=UnicodeHybrid([],[])
        for n in (128,1024,4096):
            rows=list(cases(t,n));self.assertEqual(len(rows),4)
            for ids,y in rows:
                self.assertEqual(len(ids),n);self.assertIn(y,[t.encode(str(i))[0] for i in range(10)])
                self.assertIn('记录密码：'+t.decode([y]),t.decode(ids,errors='replace'))
    def test_same_labels(self):
        t=UnicodeHybrid([],[]);self.assertEqual([y for _,y in cases(t,128)],[y for _,y in cases(t,4096)])
        with self.assertRaises(ValueError):list(cases(t,1))
    def test_split(self):self.assertFalse(set(TRAIN)&set(HELD))
