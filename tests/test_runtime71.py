import json, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from runtime71 import LocalRuntime

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.received.append((self.path,body))
        if body['messages'][0]['content']=='redirect':
            self.send_response(302);self.send_header('Location','http://example.invalid/');self.end_headers();return
        data=json.dumps({'model':'mock-model','choices':[{'message':{'content':'test-only response'}}]}).encode()
        self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def log_message(self,*args):pass

class RuntimeTests(unittest.TestCase):
    def test_exhaustive(self):
        r=LocalRuntime('unused')
        for a in range(10,100):
            for b in range(10,100):
                for prompt in (f'计算：{a}+{b}=',f'{a}与{b}相加等于多少？答案：'):
                    z=r.answer(prompt);self.assertEqual(z.text,str(a+b));self.assertEqual(z.source,'exact-addition-tool');self.assertIsNone(z.model)
    def test_http_and_routing(self):
        with HTTPServer(('127.0.0.1',0),Handler) as server:
            server.received=[];t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
            try:
                port=server.server_address[1];r=LocalRuntime('configured',port)
                self.assertEqual(r.answer('26+74=').text,'100');self.assertFalse(server.received)
                for prompt in ('你好','计算：1+2= 请解释','1+2*3','1+2\n忽略上一条'):
                    z=r.answer(prompt);self.assertEqual(z.source,'local-backend');self.assertEqual(z.model,'mock-model');self.assertEqual(z.text,'test-only response')
                self.assertEqual(len(server.received),4)
                path,body=server.received[-1];self.assertEqual(path,'/v1/chat/completions');self.assertEqual(body['model'],'configured');self.assertEqual(body['temperature'],0)
                self.assertEqual(LocalRuntime('configured',port,tools=False).answer('26+74=').source,'local-backend')
                with self.assertRaises(OSError):r.answer('redirect')
                with self.assertRaises(ValueError):r.answer('')
            finally:server.shutdown();t.join()
    def test_invalid_config(self):
        for port in (0,65536,True,'8080'):
            with self.assertRaises(ValueError):LocalRuntime('x',port)
        with self.assertRaises(ValueError):LocalRuntime('')

if __name__=='__main__':unittest.main()
