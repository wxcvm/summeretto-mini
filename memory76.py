"""Optional compact sign-projection shortlist; exact scan remains the default."""
import numpy as np
from memory75 import FastMemory

_POP = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)

class SketchMemory(FastMemory):
    def __init__(self, path, encoder, *, shortlist=0, bits=128, sketch_bytes=16*1024**2, **kwargs):
        if type(shortlist) is not int or not 0<=shortlist<=8192: raise ValueError('invalid shortlist')
        if type(bits) is not int or bits not in (64,128,256): raise ValueError('invalid bits')
        if type(sketch_bytes) is not int or not 0<=sketch_bytes<=64*1024**2: raise ValueError('invalid sketch budget')
        super().__init__(path,encoder,**kwargs)
        self.shortlist,self.bits,self.sketch_bytes=shortlist,bits,sketch_bytes
        self.projection=np.random.default_rng(7676).standard_normal((self.dim,bits)).astype(np.float32)
        self._sketch=None;self.sketch_builds=0;self.approx_queries=0
    def _pack(self,mat):
        return np.packbits(mat @ self.projection >= 0,axis=-1)
    def _index(self,scope,stamp):
        if self._sketch is not None and self._sketch[:2]==(scope,stamp):return self._sketch[2:]
        self._sketch=None
        n=self.db.execute('SELECT count(*) FROM notes n JOIN vectors74 v ON n.id=v.note_id WHERE n.scope=? AND v.encoder=? AND v.dim=?',(scope,self.identity,self.dim)).fetchone()[0]
        # Budget counts packed signatures AND numeric IDs, not temporary arrays.
        if n*(self.bits//8+8)>self.sketch_bytes or n<=self.shortlist:return None
        ids=np.empty(n,dtype=np.int64);packed=np.empty((n,self.bits//8),dtype=np.uint8);offset=0
        for keys,mat in self._blocks(scope):
            end=offset+len(keys)
            if end>n:return None
            ids[offset:end]=[i for i,k in keys];packed[offset:end]=self._pack(mat);offset=end
        if offset!=n or self._stamp()!=stamp:return None
        self._sketch=(scope,stamp,ids,packed);self.sketch_builds+=1
        return ids,packed
    def _candidate_blocks(self,scope,ids):
        for start in range(0,len(ids),512):
            group=[int(i) for i in ids[start:start+512]]
            marks=','.join('?' for _ in group)
            rows=self.db.execute('SELECT n.id,n.key,v.vec FROM notes n JOIN vectors74 v ON n.id=v.note_id WHERE n.scope=? AND v.encoder=? AND v.dim=? AND n.id IN ('+marks+')',(scope,self.identity,self.dim,*group)).fetchall()
            if not rows:continue
            if any(len(r[2])!=self.dim*4 for r in rows):raise ValueError('invalid stored vector size')
            mat=np.frombuffer(b''.join(r[2] for r in rows),dtype='<f4').reshape(-1,self.dim)
            if not np.isfinite(mat).all():raise ValueError('invalid stored vector')
            yield [(r[0],r[1]) for r in rows],mat
    def _scan(self,scope,q,limit):
        if not self.shortlist or self.db.in_transaction or self.shortlist<limit:
            return super()._scan(scope,q,limit)
        index=self._index(scope,self._stamp())
        if index is None:return super()._scan(scope,q,limit)
        ids,packed=index;sig=self._pack(q.astype(np.float32)[None,:])[0]
        dist=_POP[np.bitwise_xor(packed,sig)].sum(axis=1,dtype=np.uint16)
        # Stable ID tie break at the Hamming cutoff.
        cutoff=np.partition(dist,self.shortlist-1)[self.shortlist-1]
        better=np.flatnonzero(dist<cutoff);ties=np.flatnonzero(dist==cutoff)
        selected=np.concatenate((better,ties[:self.shortlist-len(better)]))
        ranked=self._rank(self._candidate_blocks(scope,ids[selected]),q,limit)
        self.approx_queries+=1
        if len(ranked)<limit:return super()._scan(scope,q,limit)
        return ranked
    def close(self):
        self._sketch=None;super().close()
