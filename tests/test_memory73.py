import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from memory73 import Memory,MemorySession,terms
from runtime72 import Session

class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/'memory.db';self.m=Memory(self.path)
    def tearDown(self):self.m.close();self.tmp.cleanup()
    def test_persist_update_delete(self):
        self.m.remember('a','id','旧项目代号 Alpha123');self.m.close();self.m=Memory(self.path)
        self.assertEqual(self.m.search('a','Alpha123')[0].key,'id')
        self.m.remember('a','id','新项目代号 Beta123');self.assertFalse(self.m.search('a','Alpha123'));self.assertEqual(self.m.search('a','Beta123')[0].key,'id')
        self.assertTrue(self.m.forget('a','id'));self.assertFalse(self.m.search('a','Beta123'));self.assertFalse(self.m.forget('a','id'))
    def test_scope(self):
        self.m.remember('a','same','数据库项目 secretA');self.m.remember('b','same','数据库项目 secretB')
        self.assertEqual([h.text for h in self.m.search('a','数据库项目')],['数据库项目 secretA']);self.assertFalse(self.m.search('c','数据库项目'))
    def test_query_and_limits(self):
        self.m.remember('a','id','hello world 数据库项目');self.assertEqual(self.m.search('a','"hello" OR *')[0].key,'id');self.assertFalse(self.m.search('a','??'));self.assertFalse(terms('你好'))
        with self.assertRaises(ValueError):self.m.search('a','hello',0)
        with self.assertRaises(ValueError):self.m.remember('a','id','x'*8193)
    def test_augmentation(self):
        self.m.remember('a','doc','项目名称是 Summeretto');self.m.remember('b','secret','项目名称是 Private')
        s=MemorySession('test',self.m,'a',tools=False,budget=1024)
        seen=[]
        def fake(obj,path,body=None):
            if path=='/v1/models':return {'data':[{'id':'test'}]}
            seen.append(body);return {'model':'test','choices':[{'message':{'content':'mock'}}]}
        with patch.object(Session,'_json',fake):
            self.assertEqual(s.answer('项目名称是什么？').text,'mock');self.assertEqual(s.last_sources,['doc']);content=seen[-1]['messages'][-1]['content'];self.assertIn('Summeretto',content);self.assertNotIn('Private',content);self.assertNotIn('Reference notes',s.history[0]['content'])
            s.tools=True;self.assertEqual(s.answer('26+74=').text,'100');self.assertFalse(s.last_sources);self.assertEqual(len(seen),1)
    def test_failure_and_budget(self):
        self.m.remember('a','doc','项目名称 '+('x'*300));s=MemorySession('test',self.m,'a',tools=False,budget=512,memory_budget=80)
        def fake(obj,path,body=None):
            if path=='/v1/models':return {'data':[{'id':'test'}]}
            self.assertNotIn('Reference notes',body['messages'][-1]['content']);return {'model':'wrong','choices':[{'message':{'content':'mock'}}]}
        with patch.object(Session,'_json',fake):
            with self.assertRaises(ValueError):s.answer('项目名称')
        self.assertFalse(s.history);self.assertFalse(s.last_sources)
if __name__=='__main__':unittest.main()
