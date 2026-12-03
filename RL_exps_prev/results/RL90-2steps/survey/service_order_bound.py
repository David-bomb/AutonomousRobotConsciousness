"""Lower-bound the length of first-service orders given one real action and public terrain."""
from collections import deque
from functools import lru_cache

STEPS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
INF=100000


def distances(graph, sources, terminals):
    out=[INF]*len(graph)
    queue=deque(sources)
    for s in sources:out[s]=0
    source_set=set(sources)
    while queue:
        p=queue.popleft()
        if p in terminals and p not in source_set:continue
        for q in graph[p]:
            if out[q]>out[p]+1:
                out[q]=out[p]+1
                queue.append(q)
    return out


@lru_cache(48)
def board(raw,w,h,goal):
    terrain=bytearray(raw);terrain[goal]=ord("B")
    open_road=[terrain[i]!=35 and 0<i%w<w-1 and 0<i//w<h-1 for i in range(w*h)]
    graph=[[] for _ in terrain]
    for p,road in enumerate(open_road):
        if not road:continue
        for dx,dy in STEPS:
            q=p+dx+w*dy
            if open_road[q] and (not dx*dy or open_road[p+dx] and open_road[p+w*dy]):
                graph[p].append(q)
    sites=[[i for i,c in enumerate(terrain) if c==s] for s in b"FR"]
    assert list(map(len,sites))==[2,2]
    terminals=set(sites[0]+sites[1]+[goal])
    end=[distances(graph,sites[1]+[goal],set()),distances(graph,sites[0],set())]
    legs=[[(target,distances(graph,[target],terminals),end[t][target]) for target in group]
          for t,group in enumerate(sites)]
    return graph,terrain,legs


def orders(prepared,p,q,prev,now,old,fuel,health):
    graph,terrain,legs=prepared
    if terrain[q]==66 and q!=p:return 3
    bit=0
    for t,group in enumerate(legs):
        for dest,field,second in group:
            if q!=p and terrain[q] in b"FR" and dest!=q:continue
            first=max(1+field[q],now[t],1+old[t] if q==prev and old[t] is not None else 0)
            if t==0:
                possible=first<=fuel and first+second<=2*health
            else:
                possible=first<=2*health and first+second<=fuel
            if possible:
                bit|=1<<t
                break
    return bit
