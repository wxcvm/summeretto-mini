"""Matched exact-retrieval benchmark, with a separate 100k-note scale test."""
import json,random,statistics,tempfile,time,sys
from pathlib import Path
import numpy as np
from memory74 import HybridMemory,CharHash
from memory75 import FastMemory

def fill(m,n,seed,short=False):
    r=random.Random(seed);codes=r.sample(range(10000000,99999999),n)
    tick=time.perf_counter()
    # Batch insert and index in one transaction instead of committing each record.
    with m.db:
        for i,c in enumerate(codes):
            for scope,desc in [('a','校验记录正常'),('b','其他作用域记录')]:
                text=f'设备档案编号 ZX{c}，{desc}。';key=f'id{i:06}'
                cur=m.db.execute('INSERT INTO notes(scope,key,text) VALUES(?,?,?)',(scope,key,text));m.store_vector(cur.lastrowid,m.encode(text))
    words=['电池','屏幕','充电','网络','键盘','内存','硬盘','散热'] if short else []
    for word in words:m.remember('a','short-'+word,word+'：专用部件说明。')
    return codes,words,time.perf_counter()-tick

def time_queries(fn,qs):
    times=[];correct=0;rankings=[]
    for q,key in qs:
        tick=time.perf_counter();hits=fn(q);times.append((time.perf_counter()-tick)*1000)
        correct+=int(bool(hits) and hits[0].key==key);rankings.append([h.key for h in hits])
    return dict(total=len(qs),correct=correct,median_ms=statistics.median(times),p95_ms=sorted(times)[max(0,int(.95*len(times))-1)]),rankings

def run(n,seed,queries,compare):
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'m.db';m=FastMemory(path,CharHash());codes,words,insert=fill(m,n,seed,compare);m.close()
        m=FastMemory(path,CharHash());r=random.Random(seed+1)
        groups={'identifier':[(f'ZX{codes[i]}',f'id{i:06}') for i in r.sample(range(n),queries)]}
        if words:groups['short_chinese']=[(w,'short-'+w) for w in words]
        q=groups['identifier'][0][0];tick=time.perf_counter();m.search('a',q,4);cold=(time.perf_counter()-tick)*1000
        results={};rankings={}
        for label,fn in ([('old',lambda q:HybridMemory.search(legacy,'a',q,4))] if compare else [])+[('cached',lambda q:m.search('a',q,4)),('streamed',lambda q:stream.search('a',q,4))]:
            legacy=HybridMemory(path,CharHash()) if label=='old' else None
            stream=FastMemory(path,CharHash(),cache_bytes=0) if label=='streamed' else None
            results[label]={};rankings[label]={}
            for group,qs in groups.items():results[label][group],rankings[label][group]=time_queries(fn,qs)
            if legacy:legacy.close()
            if stream:stream.close()
        stats=dict(notes=2*n+len(words),scope_a=n+len(words),seed=seed,dim=256,db_bytes=path.stat().st_size,build_seconds=insert,cold_ms=cold,matrix_bytes=m._cache[3].nbytes if m._cache else 0,cache_hits=m.cache_hits,cache_builds=m.cache_builds,results=results,cached_vs_stream_rankings_equal=rankings['cached']==rankings['streamed'],numpy=np.__version__)
        if compare:stats['old_vs_cached_rankings_equal']=rankings['old']==rankings['cached']
        m.close();return stats
if __name__=='__main__':
    large='--large' in sys.argv
    print(json.dumps(run(50000 if large else 1000,7576 if large else 7474,20 if large else 200,not large),ensure_ascii=False,indent=2))
