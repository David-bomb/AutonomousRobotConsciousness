"""Inverse covering walks on the tree of feasible observation centers."""
from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy.ndimage import minimum_filter
from maze.grid import destination
from maze.interface import Move


def reject(reason,**evidence):return dict(reason=reason,**evidence)


def rooted(adj,root):
    parent={root:None};depth={root:0};order=[root]
    for v in order:
        for u in adj[v]:
            if u not in parent:
                parent[u]=v;depth[u]=depth[v]+1;order.append(u)
    return parent,depth


def path_to_root(s,parent):
    path=[s]
    while parent[path[-1]] is not None:path.append(parent[path[-1]])
    return path


def local_order(v,children,kinds):
    """Information after returning to v from every side excursion, including entry at v."""
    length=sum(length+2 for length,p,age in children)
    kind=kinds[v]
    if kind:return length,(float(kind==1),float(kind==2)),0.
    served=[(p,age+1) for length,p,age in children if p is not None]
    if not served:return length,None,None
    k=len(served);empty=sum(length+2 for length,p,age in children if p is None)
    return length,tuple(sum(p[i] for p,age in served)/k for i in range(2)),sum(age for p,age in served)/k+empty/(k+1)


def candidate(s,core,parent,depth,adj,kinds,final_kind):
    spine=path_to_root(s,parent);used=core.union(spine);edges=len(used)-1
    length=2*edges-depth[s]+1
    def side(v,previous):
        return local_order(v,[side(u,v) for u in adj[v] if u in used and u!=previous],kinds)
    p=None;age=None
    for i,v in enumerate(spine):
        beside=[side(u,v) for u in adj[v] if u in used and (i==0 or u!=spine[i-1])
                and (i+1==len(spine) or u!=spine[i+1])]
        cost,last,elapsed=local_order(v,beside,kinds)
        if last is not None:p=last;age=elapsed
        elif age is not None:age+=cost+(i>0)
    if final_kind:p=(float(final_kind==1),float(final_kind==2));age=0.
    elif age is not None:age+=1
    order=(0.,*p) if p is not None else (1.,0.,0.)
    services=[v for v in used if kinds[v]]
    if final_kind:unordered=order;approx=0.
    elif kinds[spine[-1]]:unordered=order;approx=1.
    elif services:
        unordered=(0.,sum(kinds[v]==1 for v in services)/len(services),sum(kinds[v]==2 for v in services)/len(services))
        approx=1.+min(depth[v] for v in services)
    else:unordered=(1.,0.,0.);approx=None
    return dict(s=s,length=length,edges=edges,order=order,unordered=unordered,age=age,unordered_age=approx)


@lru_cache(maxsize=256)
def graph(memory):
    h,w=len(memory),len(memory[0])
    board=np.frombuffer("".join(memory).encode("ascii"),np.uint8).reshape(h,w)
    full=minimum_filter((board!=63).astype(np.int8),size=3,mode="constant",cval=1).astype(bool)
    ys,xs=np.where(full&np.isin(board,[46,70,82]))
    centers=set(zip(xs.tolist(),ys.tolist()));adj={}
    for xy in centers:
        adj[xy]=tuple(u for a in Move if (u:=destination(memory,xy,a)) in centers)
    return adj,[(int(x),int(y)) for y,x in zip(*np.where(np.isin(board,[35,46,66])))]


def infer(v):
    p=v.position;grid=v.memory;h,w=len(grid),len(grid[0])
    if v.last_move is None:
        if v.moved is not None or grid[p[1]][p[0]]!=".":return reject("invalid-reset")
        one=dict(s=p,length=0,edges=0,order=(1.,0.,0.),unordered=(1.,0.,0.),age=None,unordered_age=None)
        return dict(reason="ok",nodes=1,core=0,broad=[0],candidates=[one],weights=[1.],distance_top=p)
    adj,requirements=graph(grid)
    if p not in adj:return reject("missing-position")
    dx,dy=v.last_move.value
    if v.moved:
        q=(p[0]-dx,p[1]-dy)
        if q not in adj or p not in adj[q]:return reject("invalid-last-edge")
    else:
        q=p
        if destination(grid,p,v.last_move) is not None:return reject("invalid-last-hit")
    parent,depth=rooted(adj,q);component=set(parent)
    if len(component)>80:return reject("size")
    if sum(len(adj[x]) for x in component)!=2*(len(component)-1):return reject("cycle")
    starts=sorted(x for x in component if grid[x[1]][x[0]]==".")
    if not starts:return reject("no-start")
    roots=set([q]);groups=[]
    for x,y in requirements:
        if v.moved and max(abs(x-p[0]),abs(y-p[1]))<=1:continue
        obs={(xx,yy) for xx in range(x-1,x+2) for yy in range(y-1,y+2) if (xx,yy) in component}
        if not obs:return reject("missing-observer")
        if sum(parent[c] in obs for c in obs)!=len(obs)-1:return reject("disconnected-group",cell=(x,y),observers=sorted(obs))
        gate=min(obs,key=depth.__getitem__);roots.update(path_to_root(gate,parent));groups.append(obs)
    kinds={u:".FR".index(grid[u[1]][u[0]]) for u in component}
    final_kind=kinds[p] if v.moved else 0
    if final_kind or kinds[q]:broad=[final_kind or kinds[q]]
    else:
        plain={q};todo=[q];possible=set()
        for u in todo:
            for a in adj[u]:
                if kinds[a]:possible.add(kinds[a])
                elif a not in plain:plain.add(a);todo.append(a)
        if all(bool(obs&plain) for obs in groups):possible.add(0)
        broad=sorted(possible)
    options=[candidate(s,roots,parent,depth,adj,kinds,final_kind) for s in starts]
    for row in options:
        control=[value if i in broad else 0. for i,value in enumerate(row["unordered"])]
        if sum(control)<=0:raise ValueError("control has no admissible last service")
        row["unordered"]=tuple(value/sum(control) for value in control)
    _,distance=rooted(adj,p)
    lengths=np.array([r["length"] for r in options]);weights=np.exp(-(lengths-lengths.min())/4);weights/=weights.sum()
    return dict(reason="ok",nodes=len(component),core=len(roots)-1,broad=broad,candidates=options,weights=weights.tolist(),
                distance_top=min(starts,key=lambda u:(distance[u],u)))
