"""Rectangular ring and connector hypotheses derived from typed memory."""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


def ranked_layers(cells, depth):
    last = max(-1,(min(cells.shape)-3)//2)
    if last < 0:
        return []
    road = (cells != ord("#")) & (cells != ord("?"))
    wall = cells == ord("#")
    positive = np.bincount(depth[road],minlength=last+1)[:last+1]
    negative = np.bincount(depth[wall],minlength=last+1)[:last+1]
    score = 1.6*np.minimum(positive,15)-4.*np.minimum(negative,15)
    states = [[] for _ in range(last+1)]
    for start in range(min(1,last)+1):
        states[start].append((float(score[start]),(start,)))
    complete = []
    for level in range(last+1):
        for value,path in sorted(states[level],reverse=True)[:4]:
            complete.append((value-.6*max(0,last-level-3),path))
            for gap,bonus in ((2,-1.5),(3,.2),(4,.2),(5,-.6)):
                next_level = level+gap
                if next_level <= last:
                    states[next_level].append((value+score[next_level]+bonus,path+(next_level,)))
    return [path for _,path in sorted(complete,reverse=True)[:4]]


@lru_cache(maxsize=128)
def connectors(h,w,a,b):
    rays=[]
    step=np.arange(a+1,b)
    for x in range(b,w-b):
        rays.extend((step*w+x,(h-1-step)*w+x))
    for y in range(b,h-b):
        rays.extend((y*w+step,y*w+w-1-step))
    return np.asarray(rays,dtype=np.intp)


def worlds(memory,goal,edges):
    h,w=len(memory),len(memory[0])
    cells=np.frombuffer("".join(memory).encode("ascii"),np.uint8).copy().reshape(h,w)
    cells.flat[goal]=ord("B")
    y,x=np.ogrid[:h,:w]
    depth=np.minimum(np.minimum(x,w-1-x),np.minimum(y,h-1-y))
    flat=cells.ravel()
    known=flat!=ord("?")
    wall=flat==ord("#")
    fuel=np.flatnonzero(flat==ord("F"))
    repair=np.flatnonzero(flat==ord("R"))
    sites=np.r_[goal,fuel,repair]
    i,j,s1,s2=edges(h,w)
    rng=np.random.default_rng(28013)
    fields=[]
    for layers in ranked_layers(cells,depth):
        skeleton=np.isin(depth,layers).ravel()
        candidates=[]
        for a,b in zip(layers,layers[1:]):
            rays=connectors(h,w,a,b)
            rays=rays[~wall[rays].any(axis=1)]
            fixed=known[rays].any(axis=1)
            skeleton[rays[fixed].ravel()]=True
            candidates.append((rays[~fixed],int(fixed.sum())))
        for draw in range(3):
            roads=skeleton.copy()
            for rays,fixed in candidates:
                count=min(len(rays),max(0,draw+1-fixed))
                if count:
                    roads[rays[rng.choice(len(rays),count,replace=False)].ravel()]=True
            roads[known]=~wall[known]
            allowed=roads[i]&roads[j]&roads[s1]&roads[s2]
            graph=csr_matrix((np.ones(int(allowed.sum()),dtype=np.uint8),(i[allowed],j[allowed])),shape=(h*w,h*w))
            distances=shortest_path(graph,method="D",directed=True,unweighted=True,indices=sites)
            fields.append(np.minimum(distances,10000).astype(np.int32))
    return np.asarray(fields),sites
