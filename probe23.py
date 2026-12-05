"""Generated grammar/temporal integration checks, not a natural language benchmark."""
import argparse, json, random, tempfile
from pathlib import Path
from memory20 import Fact
from memory21 import TemporalMemory
from query23 import QueryEngine


def run():
    counts = {}
    for seed in (2301,2302,2303):
        rng = random.Random(seed)
        with tempfile.TemporaryDirectory() as d:
            mem = TemporalMemory(Path(d)/'m.db')
            aliases = {}; cases = []
            for i in range(32):
                k = str(i); name = '条目'+k
                aliases[k] = [name, '编号'+k, '共同'+str(i//2)]
                f = Fact(k,str(rng.randrange(100000)), 'a'); mem.revise(f,0,10)
                g = Fact(k,'different','b')
                if i%2 == 0: mem.revise(g,5,10)
                for pattern in ('请问{}是什么？','查询{}','{}是多少','{}的值是什么'):
                    cases.append((pattern.format(name), 2, 'found', f.value, {f}))
                cases.extend([('查一下编号'+k,7,'conflict' if i%2==0 else 'found',None if i%2==0 else f.value,{f,g} if i%2==0 else {f}),('查询'+name,10,'missing',None,set()),('查询不存在'+k,2,'unknown_alias',None,set()),('查询共同'+str(i//2),2,'ambiguous',None,set()),('查询'+name+'？查询其他',2,'unsupported',None,set())])
            engine = QueryEngine(TemporalMemory(Path(d)/'m.db'),aliases)
            for q,t,status,value,evidence in cases:
                r = engine.ask(q,t); c = counts.setdefault(status,dict(n=0,correct=0,evidence=0)); c['n']+=1
                c['correct']+=int((r.status,r.value)==(status,value));c['evidence']+=int(set(r.evidence)==evidence)
    return dict(scope='generated closed-grammar integration checks', seeds=[2301,2302,2303],counts=counts)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run();a.out.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2));assert all(c['n']==c['correct']==c['evidence'] for c in r['counts'].values())
