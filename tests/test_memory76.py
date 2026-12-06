import tempfile,unittest
from pathlib import Path
from memory74 import CharHash
from memory75 import FastMemory
from memory76 import SketchMemory
from memory73 import Memory

class SketchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/'db';self.m=SketchMemory(self.path,CharHash(),shortlist=8,cache_bytes=0)
        for i in range(30):self.m.remember('a',str(i),f'设备编号 ZX{i:08} 电池')
        self.m.remember('b','secret','设备编号 ZX00000001 电池')
    def tearDown(self):self.m.close();self.tmp.cleanup()
    def test_default_exact(self):
        with tempfile.TemporaryDirectory() as d:
            m=SketchMemory(Path(d)/'db',CharHash());m.remember('a','x','电池设备')
            self.assertEqual(m.vector('a','电池设备',1)[0].key,'x');self.assertIsNone(m._sketch);m.close()
    def test_scope_and_repeat(self):
        a=self.m.vector('a','设备编号 ZX00000001 电池',4);b=self.m.vector('a','设备编号 ZX00000001 电池',4)
        self.assertEqual(a,b);self.assertEqual(self.m.sketch_builds,1);self.assertEqual(self.m.approx_queries,2);self.assertNotIn('secret',[h.key for h in a])
    def test_external_change(self):
        self.m.vector('a','电池',4);old=Memory(self.path);old.forget('a','1');old.close();self.m.vector('a','电池',4);self.assertEqual(self.m.sketch_builds,2);self.assertNotIn(2,self.m._sketch[2])
    def test_budget_fallback(self):
        m=SketchMemory(self.path,CharHash(),shortlist=8,sketch_bytes=0,cache_bytes=0)
        try:self.assertEqual(m.vector('a','设备编号 ZX00000001 电池',4),FastMemory.vector(m,'a','设备编号 ZX00000001 电池',4));self.assertEqual(m.sketch_builds,0)
        finally:m.close()
    def test_rollback(self):
        q='设备编号 ZX00000001 电池';a=self.m.vector('a',q,4);self.m.db.execute('BEGIN');self.m.db.execute("DELETE FROM notes WHERE scope='a' AND key='1'");self.assertNotIn('1',[h.key for h in self.m.vector('a',q,4)]);self.m.db.rollback();self.assertEqual(a,self.m.vector('a',q,4))
