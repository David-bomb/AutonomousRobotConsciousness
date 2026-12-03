"""Grid-by-grid independent shortest schedules on actual fully specified generated hypotheses."""
from collections import Counter,deque
from common import HERE,read,write
from worlds import fastest,MODES
from verify_fast import neighbors,INF
import numpy as np

def independent(grid,p,stock,phase,first,limit=400000):
    graph=neighbors(grid);goal=next(q for q in graph if grid[q[1]][q[0]]=="B")
    def move(pos,f,h,t,a):
        q=graph[pos][a];moved=q is not None;q=q if moved else pos;s=grid[q[1]][q[0]]
        return q,100 if moved and s=="F" else f-1,100 if moved and s=="R" else h-t,1-t
    initial=move(p,*stock,phase,first);queue=deque([0]);nodes=[(*initial,-1,first)]
    past={(initial[0],initial[3]):[(initial[1],initial[2])]}
    while queue:
        i=queue.popleft();pos,f,h,t,parent,a=nodes[i]
        if pos==goal:
            seq=[];j=i
            while j>=0:seq.append(str(nodes[j][-1]));j=nodes[j][-2]
            return "reached","".join(reversed(seq)),len(nodes)
        if len(nodes)>=limit:return "budget",None,len(nodes)
        if min(f,h)<=0:continue
        for act in range(8):
            q,nf,nh,nt=move(pos,f,h,t,act)
            if q!=goal and min(nf,nh)<=0:continue
            key=q,nt;front=past.setdefault(key,[])
            if any(f0>=nf and h0>=nh for f0,h0 in front):continue
            past[key]=[(f0,h0) for f0,h0 in front if not (nf>=f0 and nh>=h0)]+[(nf,nh)]
            nodes.append((q,nf,nh,nt,i,act));queue.append(len(nodes)-1)
    return "unreachable",None,len(nodes)

def main():
    cases=[];counts=Counter();quota=Counter()
    for path in sorted((HERE/"validation").glob("*.json")):
        row=read(path)
        for z in row["states"]:
            for mode in MODES:
                key=row["tier"]+"/"+mode
                if quota[key]>=3:continue
                sample=z["models"][mode]["samples"][2]
                if sample is None:continue
                grid=sample["grid"];p=tuple(z["view"][2]);stock=tuple(z["view"][7:9]);phase=z["step"]%2
                times=fastest(grid,p,stock,phase);allowed=z["legal"];finite=[a for a in allowed if times[a]<INF]
                a=min(finite,key=lambda a:times[a]) if finite else allowed[0]
                status,seq,expanded=independent(grid,p,stock,phase,a);counts[status]+=1
                if status=="reached":assert times[a]==len(seq)
                elif status=="unreachable":assert times[a]==INF
                cases.append(dict(name=row["name"],tier=row["tier"],mode=mode,step=z["step"],position=p,stock=stock,phase=phase,
                    first=a,predicted=int(times[a]),independent=status,actions=seq,states=expanded,grid=grid,
                    measured_gauges=z["view"][5:7],previous=z["previous"],world_gauges=sample["gauges"]))
                quota[key]+=1
        if len(cases)==36:break
    write(HERE/"real-witnesses.json",dict(cases=cases,counts=counts,limits=400000));print("full grid certificates",counts,flush=True)
if __name__=="__main__":main()
