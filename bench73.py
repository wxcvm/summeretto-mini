"""Deterministic synthetic lexical lookup; no model involved."""
import json,random,tempfile,time,statistics
from pathlib import Path
from memory73 import Memory

def run():
    rng=random.Random(7373);codes=rng.sample(range(10000000,99999999),1000);queries=rng.sample(range(1000),200)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'memory.db';m=Memory(path)
        for i,c in enumerate(codes):
            m.remember('a',str(i),f'设备档案编号 ZX{c}，校验记录正常。')
            m.remember('b',str(i),f'设备档案编号 ZX{c}，其他作用域记录。')
        m.close();m=Memory(path);times=[];correct=0
        for i in queries:
            start=time.perf_counter();hits=m.search('a',f'ZX{codes[i]}',1);times.append((time.perf_counter()-start)*1000)
            correct+=int(bool(hits) and hits[0].key==str(i) and '校验记录' in hits[0].text)
        m.close();return dict(notes=2000,queries=len(queries),top1_correct=correct,median_ms=statistics.median(times),p95_ms=sorted(times)[int(.95*len(times))-1],db_bytes=path.stat().st_size,seed=7373,sqlite=__import__('sqlite3').sqlite_version)
if __name__=='__main__':print(json.dumps(run(),indent=2))
