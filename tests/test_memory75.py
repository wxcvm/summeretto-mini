import tempfile,unittest
from pathlib import Path
from memory73 import Memory
from memory74 import HybridMemory,CharHash
from memory75 import FastMemory

class FastTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.path=Path(self.tmp.name)/'db';self.m=FastMemory(self.path,CharHash(),chunk_rows=2)
        for k,t in [('a','电池 设备 ZX12345678'),('b','网络 设备 ZX87654321'),('c','散热 设备 ZX23456789')]: self.m.remember('one',k,t)
        self.m.remember('two','a','电池 另一作用域')
    def tearDown(self):self.m.close();self.tmp.cleanup()
    def test_rank_equivalence_and_cache(self):
        for q in ('设备','电池','网络','ZX12345678','不存在','?'):
            self.assertEqual(self.m.vector('one',q,3),HybridMemory.vector(self.m,'one',q,3))
            self.assertEqual(self.m.search('one',q,3),HybridMemory.search(self.m,'one',q,3))
        self.assertEqual(self.m.cache_builds,1);self.assertGreater(self.m.cache_hits,0)
    def test_local_write_and_scope(self):
        self.m.vector('one','电池',2);self.m.remember('one','a','显示器');self.assertFalse(any(h.key=='a' for h in self.m.vector('one','电池',3)))
        self.assertEqual(self.m.vector('two','电池',2)[0].key,'a');self.m.forget('two','a');self.assertFalse(self.m.vector('two','电池',2))
    def test_external_invalidation(self):
        self.m.vector('one','电池',3);old=Memory(self.path)
        try:
            old.remember('one','a','显示器');self.assertFalse(any(h.key=='a' for h in self.m.vector('one','电池',3)))
            self.m.reindex('one');self.assertEqual(self.m.vector('one','显示器',3)[0].key,'a')
            old.forget('one','a');self.assertFalse(any(h.key=='a' for h in self.m.vector('one','显示器',3)))
        finally:old.close()
    def test_stream_fallback(self):
        m=FastMemory(self.path,CharHash(),cache_bytes=0,chunk_rows=1)
        try:
            for q in ('设备','电池','网络','ZX12345678'):
                self.assertEqual(m.vector('one',q,3),HybridMemory.vector(m,'one',q,3))
            self.assertEqual(m.cache_builds,0);self.assertEqual(m.stream_scans,4)
        finally:m.close()
    def test_rollback(self):
        q='电池 设备 ZX12345678';self.assertEqual(self.m.vector('one',q,3)[0].key,'a');self.m.db.execute('BEGIN');self.m.db.execute("DELETE FROM notes WHERE scope='one' AND key='a'")
        self.assertFalse(any(h.key=='a' for h in self.m.vector('one',q,3)));self.m.db.rollback()
        self.assertEqual(self.m.vector('one',q,3)[0].key,'a')
    def test_corrupt_vector(self):
        self.m.db.execute("UPDATE vectors74 SET vec=x'00'");self.m.db.commit()
        with self.assertRaises(ValueError):self.m.vector('one','电池',3)
    def test_ties(self):
        for k in ('z','d','e'):self.m.remember('one',k,'完全相同文本')
        self.assertEqual(self.m.vector('one','完全相同文本',2),HybridMemory.vector(self.m,'one','完全相同文本',2))

if __name__=='__main__':unittest.main()
