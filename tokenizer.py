"""Deterministic byte-level BPE. PAD=0, BOS=1, EOS=2. All bytes supported."""
from collections import Counter
import re

def pieces(text):
    return re.findall(r"[0-9]|[^\W\d_]+|[ \t]+|[^\w\s]|[\s_]|.",text,flags=re.DOTALL)

class ByteBPE:
    def __init__(self,merges=()):
        self.merges=[tuple(p) for p in merges]; self.parts=[b'',b'',b'']+[bytes([i]) for i in range(256)]
        self.rank={}
        for i,(a,b) in enumerate(self.merges,259):
            if not 3<=a<i or not 3<=b<i or (a,b) in self.rank: raise ValueError('Invalid merge')
            self.parts.append(self.parts[a]+self.parts[b]); self.rank[a,b]=i
    @property
    def vocab(self): return len(self.parts)
    @staticmethod
    def merge(seq,pair,new):
        out=[]; i=0
        while i<len(seq):
            if i+1<len(seq) and (seq[i],seq[i+1])==pair: out.append(new); i+=2
            else: out.append(seq[i]); i+=1
        return out
    @classmethod
    def train(cls,texts,vocab=512):
        if vocab<259: raise ValueError('vocab must be at least 259')
        seqs=[list(b+3 for b in part.encode('utf-8')) for s in texts for part in pieces(s)]; merges=[]
        for new in range(259,vocab):
            counts=Counter()
            for s in seqs: counts.update(zip(s,s[1:]))
            if not counts: break
            pair,count=min(counts.items(),key=lambda p:(-p[1],p[0]))
            if count<2: break
            merges.append(pair); seqs=[cls.merge(s,pair,new) for s in seqs]
        return cls(merges)
    def _encode_piece(self,text):
        s=[b+3 for b in text.encode('utf-8')]
        while len(s)>1:
            candidates=[(self.rank[p],p) for p in zip(s,s[1:]) if p in self.rank]
            if not candidates: break
            new,pair=min(candidates); s=self.merge(s,pair,new)
        return s
    def encode(self,text,bos=False,eos=False):
        s=[i for part in pieces(text) for i in self._encode_piece(part)]
        return ([1] if bos else [])+s+([2] if eos else [])
    def decode(self,ids): return b''.join(self.parts[i] for i in ids).decode('utf-8',errors='replace')
