import tempfile
import unittest
from pathlib import Path
from memory20 import Fact
from memory21 import TemporalMemory
from query23 import QueryEngine


class QueryTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        self.mem = TemporalMemory(Path(d.name)/'m.db')
        self.f = Fact('a','值','source'); self.mem.revise(self.f, 0, 10)
        self.q = QueryEngine(self.mem, {'a':['甲','Ａ','共同'], 'b':['乙','共同']})

    def test_variants(self):
        for q in ('请问甲是什么？','甲的值是什么','查询甲','查一下甲','告诉我Ａ','请问甲是多少?'):
            r = self.q.ask(q, 1)
            self.assertEqual((r.status,r.value,r.evidence),('found','值',(self.f,)))

    def test_ambiguity(self):
        r = self.q.ask('查询共同', 1)
        self.assertEqual((r.status,r.candidates,r.value),('ambiguous',('a','b'),None))

    def test_missing_vs_unknown(self):
        self.assertEqual(self.q.ask('查询甲',10).status,'missing')
        self.assertEqual(self.q.ask('查询丙',1).status,'unknown_alias')

    def test_conflict(self):
        self.mem.revise(Fact('a','不同','other'),0)
        r = self.q.ask('甲是什么',1)
        self.assertEqual((r.status,r.value,len(r.evidence)),('conflict',None,2))

    def test_unsupported(self):
        for q in ('甲和乙分别是什么？','查询甲？查询乙','甲','查询甲，查询乙'):
            self.assertIn(self.q.ask(q,1).status, ('unsupported','unknown_alias'))
        with self.assertRaises(ValueError): self.q.ask('甲'*257,1)

    def test_normalization_collision(self):
        q = QueryEngine(self.mem, {'a':['Ａ'], 'b':['a']})
        self.assertEqual(q.ask('查询A',1).status,'ambiguous')
