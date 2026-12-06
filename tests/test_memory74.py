import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from memory73 import Memory,MemorySession
from memory74 import HybridMemory,CharHash,LocalEmbedding,normalized
from runtime72 import Session

class Fixture:
    identity='test-only';dim=3
    def __call__(self,text):
        return [1,0,0] if '汽车' in text or '车辆' in text else [0,1,0] if '电池' in text else [0,0,1]

class HybridTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/'m.db';self.m=HybridMemory(self.path,Fixture())
    def tearDown(self):self.m.close();self.tmp.cleanup()
    def test_vector_scope_and_short(self):
        self.m.remember('a','car','汽车保养');self.m.remember('b','secret','汽车维修');self.m.remember('a','power','电池')
        self.assertEqual([h.key for h in self.m.search('a','车辆')],['car']);self.assertEqual(self.m.search('a','电池')[0].key,'power');self.assertFalse(Memory.search(self.m,'a','电池'))
    def test_update_delete_reopen(self):
        self.m.remember('a','car','汽车');self.m.close();self.m=HybridMemory(self.path,Fixture());self.assertEqual(self.m.search('a','车辆')[0].key,'car')
        self.m.remember('a','car','电池');self.assertFalse(self.m.search('a','车辆'));self.m.forget('a','car');self.assertFalse(self.m.search('a','电池'))
        self.assertEqual(self.m.db.execute('SELECT count(*) FROM vectors74').fetchone()[0],0)
    def test_legacy_reindex_and_invalidation(self):
        old=Memory(self.path);old.remember('a','legacy','汽车');self.assertFalse(self.m.search('a','车辆'));self.assertEqual(self.m.reindex('a'),1);self.assertEqual(self.m.search('a','车辆')[0].key,'legacy')
        old.remember('a','legacy','电池');self.assertFalse(self.m.search('a','车辆'));old.close()
    def test_encoder_namespace(self):
        self.m.remember('a','car','汽车');other=Fixture();other.identity='other';m=HybridMemory(self.path,other)
        try:self.assertFalse(m.search('a','车辆'));m.reindex('a');self.assertEqual(m.search('a','车辆')[0].key,'car')
        finally:m.close()
    def test_invalid_vector_atomic(self):
        self.m.remember('a','car','汽车');self.m.encoder=lambda _: [float('nan'),0,0]
        with self.assertRaises(ValueError):self.m.remember('a','car','电池')
        self.assertEqual(Memory.search(self.m,'a','汽车'),[]) # trigram cannot match short words
        self.assertEqual(self.m.db.execute('SELECT text FROM notes').fetchone()[0],'汽车')
        self.assertRaises(ValueError,normalized,[1,2],3)
    def test_local_adapter(self):
        e=LocalEmbedding('test','rev',3)
        with patch.object(Session,'check_backend',return_value='test'),patch.object(Session,'_json',return_value={'model':'test','data':[{'index':0,'embedding':[1.,2.,3.]}]}) as call:
            self.assertEqual(e('hello'),[1.,2.,3.]);call.assert_called_once_with('/v1/embeddings',{'model':'test','input':'hello'})
        with patch.object(Session,'check_backend'),patch.object(Session,'_json',return_value={'model':'wrong','data':[]}):
            with self.assertRaises(ValueError):e('hello')
    def test_hash_and_rag(self):
        h=CharHash();self.assertEqual(h('ABC 电池'),h('abc电池'));self.assertEqual(len(h('abc')),256)
        self.m.remember('a','car','汽车保养');s=MemorySession('test',self.m,'a',tools=False)
        def fake(obj,path,body=None):
            if path=='/v1/models':return {'data':[{'id':'test'}]}
            self.assertIn('汽车保养',body['messages'][-1]['content']);return {'model':'test','choices':[{'message':{'content':'mock'}}]}
        with patch.object(Session,'_json',fake):s.answer('车辆');self.assertEqual(s.last_sources,['car'])
