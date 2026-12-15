"""Train diagnosis at first physical contact reconstructed from frozen archive actions."""
from collections import Counter,deque
import heapq
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=Path("C:/Users/David/University/Diplom")
sys.path.insert(0,str(ROOT))
from maze.grid import destination
from maze.interface import Move
MOVES=tuple(Move)
def lengths(grid,start,forbidden=()):
    d={start:0};q=deque([start])
    while q:
        u=q.popleft()
        for m in MOVES:
            v=destination(grid,u,m)
            if v is not None and v not in d and v not in forbidden:d[v]=d[u]+1;q.append(v)
    return d

def opt(sites,dist,p,step,f,h):
    todo=[(0,p,f,h)];seen={}
    while todo:
        t,u,f,h=heapq.heappop(todo)
        if sites[u]=="B":return t
        phase=(step+t)%2
        old=seen.setdefault((u,phase),[])
        if any(a>=f and b>=h for a,b in old):continue
        old.append((f,h))
        for v,k in sites.items():
            leg=dist[v].get(u,10000)
            if not leg or leg>min(f,2*h-phase):continue
            nf=100 if k=="F" else f-leg
            nh=100 if k=="R" else h-(leg+phase)//2
            if min(nf,nh)>0 or k=="B":heapq.heappush(todo,(t+leg,v,nf,nh))
    return None
def main():
    root=ROOT/"results/RL90-2steps/fuelreturn"
    w=json.loads((root/"weights.json").read_bytes())["weights"]
    maps={r["geometry"]:r for l in (ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines() if (r:=json.loads(l))}
    allrows=[]
    for stage in ("fit","pick"):
        configs=json.loads((root/("selection-"+stage+"-summary.json")).read_bytes())["candidates"]
        idx=configs.index(w)
        for line in (root/("selection-"+stage+".jsonl")).read_bytes().splitlines():
            arch=json.loads(line);trip=arch["results"][idx];row=maps[arch["geometry"]];g=row["grid"]
            if trip["first_f"] is None and trip["first_r"] is None:continue
            pos=next((x,y) for y,l in enumerate(g) for x,c in enumerate(l) if c=="A")
            sites={(x,y):c for y,l in enumerate(g) for x,c in enumerate(l) if c in "FRB"}
            t=min(i for i in [trip["first_f"],trip["first_r"]] if i is not None)
            for a in trip["actions"][:t]:
                pos=destination(g,pos,MOVES[int(a)]) or pos
            k=sites[pos]
            f=100 if k=="F" else row["fuel"]-t
            h=100 if k=="R" else row["health"]-t//2
            d={q:lengths(g,q) for q in sites}
            goal=next(p for p,c in sites.items() if c=="B")
            other=min(d[p][pos] for p,c in sites.items() if c==("R" if k=="F" else "F"))
            result=opt(sites,d,pos,t,f,h)
            allowed={p:c for p,c in sites.items() if c in (k,"B")}
            avoid=set(sites)-set(allowed)
            one={p:lengths(g,p,avoid) for p in allowed}
            oneresult=opt(allowed,one,pos,t,f,h)
            direct=one[goal].get(pos)
            assert trip["outcome"]!="SUCCESS" or result is not None
            allrows.append(dict(bank=stage,name=row["name"],kind=k,step=t,status=trip["outcome"],other=other,
                                fuel=f,health=h,goal=d[goal][pos],optimum=result,one_kind_optimum=oneresult,
                                distance_avoiding_other=direct,had_both=trip["first_f"] is not None and trip["first_r"] is not None))
    (HERE/"first-service-oracle.json").write_text(json.dumps(allrows,separators=(",",":")))
    for stage in ("fit","pick"):
        print(stage,Counter((r["kind"],r["optimum"] is not None) for r in allrows if r["bank"]==stage and r["status"]!="SUCCESS" and not r["had_both"]))
if __name__=="__main__":main()
