import hashlib,json,tempfile,threading,unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from runtime72 import Session,verify_gguf,benchmark

class Handler(BaseHTTPRequestHandler):
    def send_json(self,obj):
        data=json.dumps(obj).encode();self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        self.send_json({'data':[{'id':self.server.advertised}]})
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));self.server.received.append(body)
        self.send_json({'model':self.server.reported,'choices':[{'message':{'content':self.server.reply}}]})
    def log_message(self,*args):pass

class SessionTests(unittest.TestCase):
    def setUp(self):
        self.server=HTTPServer(('127.0.0.1',0),Handler);self.server.advertised=self.server.reported='test';self.server.reply='mock';self.server.received=[]
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start();self.s=Session('test',self.server.server_address[1])
    def tearDown(self):
        self.server.shutdown();self.thread.join();self.server.server_close()
    def test_history(self):
        self.assertEqual(self.s.answer('26+74=').text,'100');self.assertFalse(self.server.received)
        self.assertEqual(self.s.answer('上一个答案是什么？').source,'local-backend');self.assertEqual(self.server.received[-1]['messages'][1]['content'],'100');self.assertEqual(len(self.s.history),4)
        self.s.reset();self.assertEqual(self.s.history,[])
    def test_model_mismatch(self):
        self.server.advertised='wrong'
        with self.assertRaises(ValueError):self.s.answer('你好')
        self.assertFalse(self.server.received);self.assertFalse(self.s.history)
        self.server.advertised='test';self.server.reported='wrong'
        with self.assertRaises(ValueError):self.s.answer('你好')
        self.assertFalse(self.s.history)
    def test_budget_transaction(self):
        s=Session('test',self.server.server_address[1],budget=256);s.answer('x'*200);before=list(s.history)
        with self.assertRaises(ValueError):s.answer('y'*100)
        self.assertEqual(s.history,before);self.server.reply='z'*300
        with self.assertRaises(ValueError):s.answer('hi')
        self.assertEqual(s.history,before)
    def test_benchmark_provenance(self):
        r=benchmark(self.s);self.assertEqual((r['correct'],r['sources']['exact-addition-tool']),(8,8));self.assertFalse(self.server.received)
        self.s.tools=False;r=benchmark(self.s);self.assertEqual((r['correct'],r['sources']['local-backend']),(0,8));self.assertEqual(len(self.server.received),8)
        self.server.reported='wrong';r=benchmark(self.s);self.assertEqual(r['sources']['error'],8)
    def test_weight_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.gguf';raw=b'GGUF'+b'fake fixture, not model weights';p.write_bytes(raw);h=hashlib.sha256(raw).hexdigest();self.assertEqual(verify_gguf(p,h),h)
            with self.assertRaises(ValueError):verify_gguf(p,'0'*64)
            p.write_bytes(b'bad!')
            with self.assertRaises(ValueError):verify_gguf(p,hashlib.sha256(b'bad!').hexdigest())
if __name__=='__main__':unittest.main()
