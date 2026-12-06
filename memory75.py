"""Bounded single-scope vector cache and chunked NumPy exact scan."""
import heapq
import numpy as np
from memory73 import Hit
from memory74 import HybridMemory

class FastMemory(HybridMemory):
    def __init__(self, path, encoder, *, cache_bytes=64*1024**2, chunk_rows=2048, **kwargs):
        if type(cache_bytes) is not int or not 0 <= cache_bytes <= 512*1024**2:
            raise ValueError('invalid matrix cache budget')
        if type(chunk_rows) is not int or not 1 <= chunk_rows <= 8192:
            raise ValueError('invalid chunk rows')
        super().__init__(path, encoder, **kwargs)
        self.cache_bytes, self.chunk_rows = cache_bytes, chunk_rows
        self._cache = None
        self.cache_hits = self.cache_builds = self.stream_scans = 0

    def _stamp(self):
        return (self.db.execute('PRAGMA data_version').fetchone()[0], self.db.total_changes)

    def _rows(self, scope):
        return self.db.execute('SELECT n.id,n.key,v.vec FROM notes n JOIN vectors74 v ON n.id=v.note_id WHERE n.scope=? AND v.encoder=? AND v.dim=? ORDER BY n.id', (scope,self.identity,self.dim))

    def _blocks(self, scope):
        cursor = self._rows(scope)
        while True:
            rows = cursor.fetchmany(self.chunk_rows)
            if not rows: break
            if any(len(r[2]) != self.dim*4 for r in rows):
                raise ValueError('invalid stored vector size')
            mat = np.frombuffer(b''.join(r[2] for r in rows), dtype='<f4').reshape(-1,self.dim)
            if not np.isfinite(mat).all(): raise ValueError('invalid stored vector')
            yield [(r[0],r[1]) for r in rows], mat

    def _rank(self, blocks, q, limit):
        q_python = q.tolist()
        def candidates():
            for keys, mat in blocks:
                scores = np.einsum('ij,j->i', mat, q, dtype=np.float64, optimize=False)
                # Recover the previous Python summation order for close scores.
                # Stored rows and query are normalized; allow ample FP64 slack.
                eps = 1e-10
                cutoff = self.min_cosine
                if len(scores) > limit:
                    cutoff = max(cutoff, float(np.partition(scores, -limit)[-limit]))
                for i in np.flatnonzero(scores >= cutoff - eps):
                    i = int(i)
                    exact = sum(a*b for a,b in zip(q_python,mat[i].tolist()))
                    if exact >= self.min_cosine:
                        ident,key = keys[i]
                        yield (-exact, key, ident)
        return heapq.nsmallest(limit, candidates())

    def _scan(self, scope, q, limit):
        stamp = self._stamp()
        # Never cache an uncommitted view: rollbacks do not undo total_changes.
        if self.db.in_transaction:
            self.stream_scans += 1
            return self._rank(self._blocks(scope),q,limit)
        if self._cache is not None:
            s, version, keys, mat = self._cache
            if s == scope and version == stamp:
                self.cache_hits += 1
                return self._rank(((keys,mat),),q,limit)
            self._cache = None
        n = self.db.execute('SELECT count(*) FROM notes n JOIN vectors74 v ON n.id=v.note_id WHERE n.scope=? AND v.encoder=? AND v.dim=?',(scope,self.identity,self.dim)).fetchone()[0]
        if n > 100000 or n*self.dim*4 > self.cache_bytes or not self.cache_bytes:
            self.stream_scans += 1
            return self._rank(self._blocks(scope),q,limit)
        mat = np.empty((n,self.dim),dtype=np.float32); keys=[]; offset=0
        for ids, block in self._blocks(scope):
            end = offset+len(ids)
            if end > n: # concurrent growth between count and scan
                self.stream_scans += 1
                return self._rank(self._blocks(scope),q,limit)
            mat[offset:end] = block; keys.extend(ids); offset=end
        if offset != n or self._stamp() != stamp:
            self.stream_scans += 1
            return self._rank(self._blocks(scope),q,limit)
        self._cache = (scope,stamp,keys,mat); self.cache_builds += 1
        return self._rank(((keys,mat),),q,limit)

    def vector(self, scope, query, limit):
        q = np.asarray(self.encode(query),dtype=np.float64)
        if not np.any(q): return []
        # External or local changes invalidate the cache. Retry once if detected
        # during ranking/fetch; not a multi-client transaction guarantee.
        for _ in range(2):
            stamp = self._stamp(); ranked=self._scan(scope,q,limit); hits=[]
            for _,key,ident in ranked:
                row=self.db.execute('SELECT text FROM notes WHERE id=? AND scope=? AND key=?',(ident,scope,key)).fetchone()
                if row is not None: hits.append(Hit(key,row[0]))
            if self._stamp()==stamp: return hits
            self._cache=None
        raise RuntimeError('memory modified during vector search; retry')

    def close(self):
        self._cache=None
        super().close()
