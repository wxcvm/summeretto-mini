import unittest
from memory20 import Fact, Memory, Recall


class MemoryTests(unittest.TestCase):
    def test_missing(self):
        self.assertEqual(Memory([Fact('other','v','s')]).query('key'), Recall('missing',None,()))

    def test_duplicate_and_provenance(self):
        a,b = Fact('k','v','a'),Fact('k','v','b')
        self.assertEqual(Memory([b,a,b]).query('k'),Recall('found','v',(a,b)))

    def test_conflict_no_last_write(self):
        a,b = Fact('k','a','s'),Fact('k','b','s')
        for facts in ([a,b],[b,a]):
            self.assertEqual(Memory(facts).query('k'),Recall('conflict',None,(a,b)))

    def test_incremental(self):
        m = Memory(); m.add(Fact('k','v','s'))
        self.assertEqual(m.query('k').value,'v')
        m.add(Fact('k','w','s2'))
        self.assertEqual(m.query('k').status,'conflict')

    def test_invalid(self):
        with self.assertRaises(ValueError): Fact('k','v',' ')
        with self.assertRaises(TypeError): Memory([('k','v','s')])
        with self.assertRaises(ValueError): Memory().query('')
