import hashlib
import re
import tempfile
import unittest
from pathlib import Path
from bench77 import evaluate,score,verify

class BenchTests(unittest.TestCase):
    def test_score(self):
        self.assertTrue(score(' １２３\n','123'))
        self.assertFalse(score('答案是123','123'))
    def test_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fixture';p.write_bytes(b'test only')
            self.assertEqual(verify(p,hashlib.sha256(b'test only').hexdigest()),hashlib.sha256(b'test only').hexdigest())
            with self.assertRaises(ValueError):verify(p,'0'*64)
    def test_harness_fixture(self):
        def fixture(prompt):
            hit=re.search(r'校验码是(\d+)。',prompt)
            return hit[1] if hit else 'fixture'
        r=evaluate(fixture)
        self.assertEqual(len(r['rows']),24)
        self.assertEqual(r['summary']['arithmetic'],{'correct':0,'total':8})
        self.assertEqual(r['summary']['no_context'],{'correct':0,'total':8})
        self.assertEqual(r['summary']['retrieved_context'],{'correct':8,'total':8})
        self.assertTrue(all(len(x['sources'])==1 for x in r['rows'] if x['group']=='retrieved_context'))
    def test_no_fabricated_result(self):
        def fail(prompt):raise RuntimeError('backend unavailable')
        with self.assertRaises(RuntimeError):evaluate(fail)
