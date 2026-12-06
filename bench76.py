"""Compare compact approximate vector shortlist with exact warm search."""
import json,random,statistics,tempfile,time
from pathlib import Path
from bench75 import fill
from memory74 import CharHash
from memory75 import FastMemory
from memory76 import SketchMemory

def run(n=50000,queries=40):
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'m.db';base=FastMemory(path,CharHash());codes,_,build=fill(base,n,7676);base.close()
        r=random.Random(7677);qs=[(f'ZX{codes[i]}',f'id{i:06}') for i in r.sample(range(n),queries)]
        exact=FastMemory(path,CharHash());t=time.perf_counter();exact.vector('a',qs[0][0],4);cold=(time.perf_counter()-t)*1000
        truth=[];times=[]
        for q,_ in qs:
            t=time.perf_counter();truth.append([h.key for h in exact.vector('a',q,4)]);times.append((time.perf_counter()-t)*1000)
        results={'exact':dict(median_ms=statistics.median(times),cold_ms=cold,bytes=exact._cache[3].nbytes,identifier_top1=sum(bool(a) and a[0]==k for a,(_,k) in zip(truth,qs)))};exact.close()
        for k in (256,1024):
            m=SketchMemory(path,CharHash(),shortlist=k,cache_bytes=0);t=time.perf_counter();m.vector('a',qs[0][0],4);cold=(time.perf_counter()-t)*1000
            times=[];hybrid_times=[];ranks=[];hybrid_correct=0
            for q,key in qs:
                t=time.perf_counter();ranks.append([h.key for h in m.vector('a',q,4)]);times.append((time.perf_counter()-t)*1000)
                t=time.perf_counter();hits=m.search('a',q,4);hybrid_times.append((time.perf_counter()-t)*1000);hybrid_correct+=int(bool(hits) and hits[0].key==key)
            results[str(k)]=dict(median_ms=statistics.median(times),hybrid_median_ms=statistics.median(hybrid_times),cold_ms=cold,bytes=sum(a.nbytes for a in m._sketch[2:]),exact_recall_at4=sum(len(set(a)&set(b)) for a,b in zip(truth,ranks))/sum(map(len,truth)),exact_top1_agreement=sum(bool(a) and bool(b) and a[0]==b[0] for a,b in zip(truth,ranks)),identifier_top1=sum(bool(a) and a[0]==key for a,(_,key) in zip(ranks,qs)),hybrid_identifier_top1=hybrid_correct,approx_queries=m.approx_queries,stream_scans=m.stream_scans)
            m.close()
        return dict(notes=2*n,scope=n,queries=queries,build_seconds=build,db_bytes=path.stat().st_size,results=results)
if __name__=='__main__': print(json.dumps(run(),indent=2))
