"""Independent eight-way graph distances, physical branches from identical synthetic roots and mask losses."""
from collections import Counter,deque
from itertools import combinations
from hashlib import sha256
from math import log
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]
from maze.environment import Environment
from maze.levels import Level
from policy import MOVES,BlindView

def graph(grid):
    free={(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c!="#"}
    adj={}
    for x,y in free:
        adj[x,y]={}
        for i,m in enumerate(MOVES):
            dx,dy=m.value
            if (x+dx,y+dy) in free and (x+dx,y) in free and (x,y+dy) in free:
                adj[x,y][i]=(x+dx,y+dy)
    return adj

def distances(adj,sources):
    d=dict.fromkeys(sources,0)
    todo=deque(d)
    while todo:
        v=todo.popleft()
        for u in adj[v].values():
            if u not in d:
                d[u]=d[v]+1
                todo.append(u)
    return d

def local_masks():
    center=(1,1)
    others=[(x,y) for y in range(3) for x in range(3) if (x,y)!=center]
    counts=Counter()
    for ix in range(256):
        free={center}|{v for i,v in enumerate(others) if ix&(1<<i)}
        grid=["".join("." if (x,y) in free else "#" for x in range(3)) for y in range(3)]
        adj=graph(grid)
        single={v:distances(adj,[v]) for v in free}
        for k in range(min(2,len(free))+1):
            for sites in combinations(free,k):
                d=distances(adj,sites)
                a=d.get(center)
                dec={i:u for i,u in adj[center].items() if a is not None and d.get(u)==a-1}
                assert bool(dec)==(a is not None and a>0)
                counts["queries"]+=1
                counts["positive"]+=bool(dec)
                counts["multiple"]+=len(dec)>1
                if dec:
                    nearest={s for s in sites if single[s].get(center)==a}
                    for u in dec.values():
                        nearest_u={s for s in sites if single[s].get(u)==d[u]}
                        assert nearest_u and nearest_u<=nearest
                        counts["decreasing_edges"]+=1
    return counts

def branches(rows,prefix=(),fuel=100):
    level=Level.parse("\n".join(["synthetic",f"{fuel} 100",*rows]))
    adj=graph(level.grid)
    d=[distances(adj,[(x,y) for y,row in enumerate(level.grid) for x,c in enumerate(row) if c==s]) for s in "FR"]
    def root():
        env=Environment(level)
        for i in prefix:
            env.step(MOVES[i])
        return env
    old=root()
    v=BlindView.observe(old.view)
    rs=(v.fuel_distance,v.repair_distance)
    assert rs==tuple(z.get(v.position) for z in d)
    sets=[[],[]]
    endings={}
    for i,neighbor in adj[v.position].items():
        e=root()
        assert BlindView.observe(e.view)==v
        future=e.step(MOVES[i])
        assert future.moved and e.position==neighbor
        new=(future.fuel_distance,future.repair_distance)
        assert tuple(z.get(neighbor) for z in d)==new
        for j in range(2):
            if rs[j] is not None and new[j]==rs[j]-1:
                sets[j].append(i)
        endings[i]=e.status.name
    assert [bool(x) for x in sets]==[n is not None and n>0 for n in rs]
    return v,dict(readings=rs,masks=sets,terminals=endings)

def mask_distributions():
    masks=range(1,8)
    def mix(masses):
        return {s:.93*masses.get(s,0)+.07/7 for s in masks}
    a=mix({3:.4,4:.4,1:.2})
    b=mix({5:.4,2:.4,1:.2})
    def marginals(p):
        return [sum(v for s,v in p.items() if s&(1<<i)) for i in range(3)]
    def entropy(ref,p):
        return -sum(v*log(p[s]) for s,v in ref.items())
    ma,mb=marginals(a),marginals(b)
    assert all(abs(q-z)<1e-12 for q,z in zip(ma,mb)) and ma[0]>ma[1]
    assert abs(sum(a.values())-1)<1e-12 and abs(sum(b.values())-1)<1e-12
    assert entropy(a,a)<entropy(a,b)
    return dict(marginals=ma,bayes_single_action=0,own_NLL=entropy(a,a),other_NLL=entropy(a,b))

def main():
    visible=["#######","#..F..#",None,"#..A..#","###B###"]
    cases=[]
    views=[]
    for row in ("#.#####","#####.#"):
        visible[2]=row
        v,report=branches(visible)
        cases.append(report)
        views.append(v)
    assert views[0]==views[1] and [r["masks"][0] for r in cases]==[[3],[1]]
    assert all(r["terminals"][2]=="SUCCESS" for r in cases)
    for line,prefix,fuel in (("F.A.FB",(),100),("AF.B",(1,),100),("A.FB",(),1)):
        cases.append(branches([line],prefix,fuel)[1])
    assert set(cases[2]["masks"][0])=={1,3} and cases[3]["readings"][0]==0
    assert cases[-1]["terminals"][1]=="EMPTY" and cases[-1]["masks"][0]==[1]
    result=dict(windows=256,local=local_masks(),physical_cases=cases,identical_BlindViews=views[0]==views[1],
                physical_branches=sum(len(r["terminals"]) for r in cases),normalization=mask_distributions(),
                physics_sha256=sha256((ROOT/"maze/environment.py").read_bytes()).hexdigest())
    with (HERE/"F80-M.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result["local"]),result["physical_branches"],result["normalization"])
if __name__=="__main__":
    main()
