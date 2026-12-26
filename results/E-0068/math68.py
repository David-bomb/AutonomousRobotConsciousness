"""H-M compares geometric explanations with explicit short center sequences. No episodes."""
from collections import Counter
import itertools
from common68 import BlindView,MOVES,RUN,save
from history68 import infer
from maze.grid import cell,destination
from maze.interface import Move


def fixture(roads,services,walk):
    w=h=8
    ground=tuple("".join(services.get((x,y),"." if (x,y) in roads else "#") for x in range(w)) for y in range(h))
    exposed={(x,y) for cx,cy in walk for y in range(max(0,cy-1),min(h,cy+2)) for x in range(max(0,cx-1),min(w,cx+2))}
    memory=tuple("".join(ground[y][x] if (x,y) in exposed or (x,y) in services else "?" for x in range(w)) for y in range(h))
    p=walk[-1];prev=walk[-2];window=tuple("".join(cell(ground,p[0]+i,p[1]+j) for i in (-1,0,1)) for j in (-1,0,1))
    v=BlindView(memory,window,p,0,1,None,None,Move((p[0]-prev[0],p[1]-prev[1])),True)
    return v,ground,exposed


def short(roads,ground,start,p,last,coverage,services,max_steps):
    windows={u:{(x,y) for y in range(max(0,u[1]-1),min(len(ground),u[1]+2))
                   for x in range(max(0,u[0]-1),min(len(ground[0]),u[0]+2))} for u in roads}
    adjacency={u:[(m,n) for m in MOVES if (n:=destination(ground,u,m)) in roads] for u in roads}
    fringe=[(start,windows[start],0,None)];solutions=[]
    for t in range(1,max_steps+1):
        next_states=[]
        for u,seen,k,age in fringe:
            for m,point in adjacency[u]:
                observed=seen|windows[point];kind=k;since=None if age is None else age+1
                if point in services:kind="FR".index(services[point])+1;since=0
                next_states.append((point,observed,kind,since))
                if point==p and m==last and coverage-services.keys()<=observed:solutions.append((kind,since))
        if solutions:return t,solutions
        fringe=next_states
    raise AssertionError("bounded reference did not finish")


def main():
    out=RUN/"H-M";out.mkdir(parents=True,exist_ok=False)
    u=[(2,2),(2,3),(2,4),(3,4),(4,4),(4,3),(4,2)]
    v,ground,seen=fixture(set(u),{},u+list(reversed(u[3:-1])))
    refusal=infer(v);assert refusal["reason"]=="disconnected-group"
    left=[(3,3),(2,3),(1,3),(2,3),(3,3)]
    right=[(4,3),(5,3),(4,3),(3,3)]
    walk=left+right+[(3,4)];services={(1,3):"F",(5,3):"R"}
    v,ground,seen=fixture(set(walk),services,walk)
    r=infer(v);assert r["reason"]=="ok"
    row=next(o for o in r["candidates"] if o["s"]==walk[0])
    length,options=short(set(walk),ground,walk[0],v.position,v.last_move,seen,services,len(walk)-1)
    assert row["length"]==length and set(r["broad"])=={1,2}
    q=Counter(k for k,age in options)
    for k in (1,2):assert abs(row["order"][k]-q[k]/len(options))<1e-10
    mean=sum(age for k,age in options)/len(options)
    assert abs(row["age"]-mean)<1e-10
    result=dict(u=refusal,length=length,ways=len(options),last_types=dict(q),mean_age=mean,model=row,broad=r["broad"])
    save(out/"result.json",result);print(result)


if __name__=="__main__":main()
