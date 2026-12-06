"""Compare lexical and offline character-feature hybrid on fixed synthetic records."""
import json,random,tempfile,time,statistics
from pathlib import Path
from memory73 import Memory
from memory74 import HybridMemory,CharHash

def run():
    rng=random.Random(7474);codes=rng.sample(range(10000000,99999999),1000)
    short=['电池','屏幕','充电','网络','键盘','内存','硬盘','散热']
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'m.db';m=HybridMemory(path,CharHash())
        for i,c in enumerate(codes):
            m.remember('a',f'id{i:04}',f'设备档案编号 ZX{c}，校验记录正常。')
            m.remember('b',f'id{i:04}',f'设备档案编号 ZX{c}，其他作用域记录。')
        for word in short:m.remember('a','short-'+word,word+'：专用部件说明。')
        m.close();m=HybridMemory(path,CharHash());results={}
        groups={'identifier':[(f'ZX{codes[i]}',f'id{i:04}') for i in rng.sample(range(1000),200)],'short_chinese':[(w,'short-'+w) for w in short]}
        for label,fn in [('legacy',lambda q:Memory.search(m,'a',q,1)),('hybrid',lambda q:m.search('a',q,1))]:
            results[label]={}
            for group,qs in groups.items():
                times=[];correct=0
                for q,key in qs:
                    start=time.perf_counter();hits=fn(q);times.append((time.perf_counter()-start)*1000);correct+=int(bool(hits) and hits[0].key==key)
                results[label][group]={'correct':correct,'total':len(qs),'median_ms':statistics.median(times),'p95_ms':sorted(times)[max(0,int(.95*len(times))-1)]}
        m.close();return dict(notes=2008,dimension=256,seed=7474,db_bytes=path.stat().st_size,results=results)
if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))
