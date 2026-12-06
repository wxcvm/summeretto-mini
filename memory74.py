"""Scoped hybrid lexical/vector retrieval, with explicit encoder provenance."""
import hashlib
import math
import re
import struct
import unicodedata
from memory73 import Memory, Hit
from runtime72 import Session

class CharHash:
    """Offline lexical features, NOT a trained semantic embedding."""
    def __init__(self, dim=256):
        if type(dim) is not int or not 32<=dim<=4096: raise ValueError('invalid dimension')
        self.dim=dim; self.identity=f'charhash-v1:{dim}'
    def __call__(self,text):
        s=''.join(c for c in unicodedata.normalize('NFKC',text).casefold() if c.isalnum())
        v=[0.]*self.dim
        for n in (2,3):
            for i in range(len(s)-n+1):
                h=int.from_bytes(hashlib.blake2b(s[i:i+n].encode(),digest_size=8).digest(),'little')
                v[h%self.dim]+=1 if h>>63 else -1
        return v

class LocalEmbedding:
    """Optional loopback OpenAI-compatible embeddings service; no auto-download."""
    def __init__(self,model,revision,dim,port=18072,timeout=30):
        Memory.validate(revision,128)
        if type(dim) is not int or not 1<=dim<=4096: raise ValueError('invalid dimension')
        self.session=Session(model,port,timeout,tools=False);self.dim=dim
        self.identity=f'local-v1:{model}:{revision}:{dim}'
    def __call__(self,text):
        self.session.check_backend()
        r=self.session._json('/v1/embeddings',{'model':self.session.model,'input':text})
        if r.get('model')!=self.session.model or len(r['data'])!=1 or r['data'][0].get('index')!=0:raise ValueError('embedding response mismatch')
        return r['data'][0]['embedding']

def normalized(v,dim):
    v=list(v)
    if len(v)!=dim or any(type(x) not in (float,int) or not math.isfinite(x) for x in v):raise ValueError('invalid vector')
    norm=math.hypot(*v)
    if not math.isfinite(norm):raise ValueError('invalid norm')
    return [x/norm for x in v] if norm else [0.]*dim

class HybridMemory(Memory):
    def __init__(self,path,encoder,*,min_cosine=.25):
        Memory.validate(encoder.identity,512)
        if type(encoder.dim) is not int or not 1<=encoder.dim<=4096:raise ValueError('invalid encoder dimension')
        if not 0<min_cosine<=1:raise ValueError('invalid similarity threshold')
        self.encoder,self.dim,self.identity,self.min_cosine=encoder,encoder.dim,encoder.identity,min_cosine
        super().__init__(path)
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS vectors74(note_id INTEGER NOT NULL, encoder TEXT NOT NULL,
          dim INTEGER NOT NULL, vec BLOB NOT NULL, PRIMARY KEY(note_id,encoder));
        CREATE TRIGGER IF NOT EXISTS vectors74_ad AFTER DELETE ON notes BEGIN
          DELETE FROM vectors74 WHERE note_id=old.id; END;
        CREATE TRIGGER IF NOT EXISTS vectors74_au AFTER UPDATE OF text ON notes BEGIN
          DELETE FROM vectors74 WHERE note_id=old.id; END;
        ''')
    def encode(self,text):return normalized(self.encoder(text),self.dim)
    def store_vector(self,n,v):
        self.db.execute('INSERT OR REPLACE INTO vectors74 VALUES(?,?,?,?)',(n,self.identity,self.dim,struct.pack(f'<{self.dim}f',*v)))
    def remember(self,scope,key,text):
        self.validate(scope,128);self.validate(key,128);self.validate(text,8192)
        v=self.encode(text) # Fail before modifying data if encoder is unavailable.
        with self.db:
            self.db.execute('INSERT INTO notes(scope,key,text) VALUES(?,?,?) ON CONFLICT(scope,key) DO UPDATE SET text=excluded.text',(scope,key,text))
            n=self.db.execute('SELECT id FROM notes WHERE scope=? AND key=?',(scope,key)).fetchone()[0]
            self.store_vector(n,v)
    def reindex(self,scope):
        self.validate(scope,128);count=0
        rows=self.db.execute('SELECT id,text FROM notes WHERE scope=?',(scope,)).fetchall()
        for n,text in rows:
            v=self.encode(text)
            with self.db:
                # Lock writes before checking that the source has not changed.
                self.db.execute('BEGIN IMMEDIATE')
                if self.db.execute('SELECT 1 FROM notes WHERE id=? AND scope=? AND text=?',(n,scope,text)).fetchone():
                    self.store_vector(n,v);count+=1
        return count
    def lexical(self,scope,query,limit):
        # FTS5 trigram cannot match a two-character word. Explicit substring fallback.
        q=query.strip()
        if 1<=len(q)<=2 and all(c.isalnum() for c in q):
            return [Hit(*r) for r in self.db.execute('SELECT key,text FROM notes WHERE scope=? AND instr(lower(text),lower(?))>0 ORDER BY id LIMIT ?',(scope,q,limit))]
        return super().search(scope,query,limit)
    def vector(self,scope,query,limit):
        q=self.encode(query);scores=[]
        if not any(q):return []
        for key,text,blob in self.db.execute('SELECT n.key,n.text,v.vec FROM notes n JOIN vectors74 v ON n.id=v.note_id WHERE n.scope=? AND v.encoder=? AND v.dim=?',(scope,self.identity,self.dim)):
            v=struct.unpack(f'<{self.dim}f',blob);score=sum(a*b for a,b in zip(q,v))
            if score>=self.min_cosine:scores.append((score,key,text))
        scores.sort(key=lambda r:(-r[0],r[1]));return [Hit(key,text) for _,key,text in scores[:limit]]
    def search(self,scope,query,limit=4):
        self.validate(scope,128);self.validate(query,4096)
        if type(limit) is not int or not 1<=limit<=20:raise ValueError('invalid limit')
        candidates=min(20,max(10,limit*3));scores={};hits={}
        for ranked in (self.lexical(scope,query,candidates),self.vector(scope,query,candidates)):
            for rank,h in enumerate(ranked,1):
                scores[h.key]=scores.get(h.key,0)+1/(60+rank);hits[h.key]=h
        return [hits[k] for k in sorted(scores,key=lambda k:(-scores[k],k))[:limit]]
