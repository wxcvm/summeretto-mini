import tempfile
import unittest
from pathlib import Path
from memory20 import Fact, Recall
from memory21 import TemporalMemory


class TemporalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'memory.db'
        self.m = TemporalMemory(self.path)

    def test_restart_and_history(self):
        a, b = Fact('k', 'old', 's'), Fact('k', 'new', 's')
        self.m.revise(a, 10)
        self.m.revise(b, 20)
        m = TemporalMemory(self.path)
        self.assertEqual(m.query('k', 9).status, 'missing')
        self.assertEqual(m.query('k', 19), Recall('found', 'old', (a,)))
        self.assertEqual(m.query('k', 20), Recall('found', 'new', (b,)))

    def test_expiry_gap(self):
        self.m.revise(Fact('k', 'a', 's'), 10, 20)
        self.m.revise(Fact('k', 'b', 's'), 30)
        self.assertEqual(self.m.query('k', 20).status, 'missing')
        self.assertEqual(self.m.query('k', 29).status, 'missing')
        self.assertEqual(self.m.query('k', 30).value, 'b')

    def test_source_conflict_and_resolution(self):
        a, b = Fact('k', 'a', 's'), Fact('k', 'b', 't')
        self.m.revise(a, 0)
        self.m.revise(b, 5, 10)
        self.assertEqual(self.m.query('k', 5), Recall('conflict', None, (a,b)))
        self.assertEqual(self.m.query('k', 10), Recall('found', 'a', (a,)))

    def test_replay_and_rejected_revision(self):
        a = Fact('k', 'a', 's')
        self.m.revise(a, 10, 30)
        self.m.revise(a, 10, 30)
        for t in (9, 10):
            with self.assertRaises(ValueError): self.m.revise(Fact('k','b','s'), t)
        self.assertEqual(self.m.query('k', 29).evidence, (a,))
        self.assertEqual(self.m.query('k', 30).status, 'missing')

    def test_invalid(self):
        for t in (-1, 1.5, True, 2**63):
            with self.assertRaises(ValueError): self.m.query('k', t)
        with self.assertRaises(ValueError): self.m.revise(Fact('k','a','s'), 2, 2)
        with self.assertRaises(ValueError): self.m.query('', 0)

    def test_truncate_finite_interval_and_literal_keys(self):
        k = "x' OR 1=1 --"
        self.m.revise(Fact(k,'a','s'), 0, 100)
        self.m.revise(Fact(k,'b','s'), 20, 30)
        self.assertEqual(self.m.query(k, 19).value, 'a')
        self.assertEqual(self.m.query(k, 20).value, 'b')
        self.assertEqual(self.m.query(k, 30).status, 'missing')
        self.assertEqual(self.m.query('x', 20).status, 'missing')
