import unittest,random
from train62 import component,examples,SEED
class CurriculumTests(unittest.TestCase):
    def test_components(self):
        for a in range(10,100):
            for b in range(10,100):
                u=int(component(a,b,0)[1]);c=int(component(a,b,1)[1]);t=int(component(a,b,2)[1]);self.assertEqual(10*t+u,a+b);self.assertIn(c,(0,1))
    def test_matched(self):
        r=random.Random(SEED);s=random.Random(SEED)
        for i in range(32):
            a=examples(r,i,False);b=examples(s,i,True);self.assertEqual(a[:8],b[:8]);self.assertEqual(len(a),len(b))
