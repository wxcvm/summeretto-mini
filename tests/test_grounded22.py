import json
import tempfile
import unittest
from pathlib import Path
import torch
from memory20 import Fact
from memory21 import TemporalMemory
from grounded22 import answer, StyleScorer
from budget11 import Config
from moe12 import MiniMoE
from model import UnicodeHybrid


class GroundedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.m = TemporalMemory(Path(tmp.name)/'m.db')

    def test_found_and_escaping(self):
        f = Fact('k','a\n"b"','s'); self.m.revise(f, 0)
        for style in (0, 1, 99, True, None):
            r = answer(self.m,'k',0,lambda *_: style)
            self.assertEqual((r.status,r.value,r.evidence),('found',f.value,(f,)))
            self.assertEqual(json.loads(r.text.split(': ',1)[1]), f.value)

    def test_missing_and_conflict_bypass_lm(self):
        def fail(*_): self.fail('LM must not run')
        self.assertEqual(answer(self.m,'k',0,fail).status,'missing')
        self.m.revise(Fact('k','a','s'),0); self.m.revise(Fact('k','b','t'),0)
        r = answer(self.m,'k',0,fail)
        self.assertEqual((r.status,r.value,len(r.evidence)),('conflict',None,2))

    def test_temporal_update(self):
        self.m.revise(Fact('k','a','s'),0); self.m.revise(Fact('k','b','s'),10,20)
        self.assertEqual(answer(self.m,'k',9).value,'a')
        self.assertEqual(answer(self.m,'k',10).value,'b')
        self.assertEqual(answer(self.m,'k',20).status,'missing')

    def test_real_scorer_and_budget(self):
        t=UnicodeHybrid([],[]); m=MiniMoE(Config(1,32,4,2,48,t.vocab),48)
        scorer=StyleScorer(m,t)
        self.assertIn(scorer('k','a'),(0,1))
        self.assertIsNone(scorer('k'*100,'a'))
        self.m.revise(Fact('k'*100,'a','s'),0)
        r=answer(self.m,'k'*100,0,scorer)
        self.assertEqual((r.value,r.style),('a',None))
