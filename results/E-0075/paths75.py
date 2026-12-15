"""Physical path support and UST inclusion probabilities on the contracted multigraph."""
from collections import deque
from functools import lru_cache
import numpy as np
from scipy.linalg import cho_factor,cho_solve

class Transfer:
    def __init__(self,n,ends,conductance=None):
        self.n=n;self.ends=np.asarray(ends,dtype=np.int32).reshape(-1,2)
        b=np.zeros((n,len(ends)),np.float64)
        if len(ends):
            j=np.arange(len(ends))
            b[self.ends[:,0],j]+=1;b[self.ends[:,1],j]-=1
        if conductance is not None:b*=np.sqrt(np.asarray(conductance))[None,:]
        self.b=b[:-1]
        self.kernel=None
    def allowed(self,indices):
        # The path is physically simple, but the union with compulsory roads may cycle.
        parent={}
        def label(u):
            while u in parent:u=parent[u]
            return u
        for e in indices:
            u,v=self.ends[e];a,b=label(u),label(v)
            if a==b:return False
            parent[a]=b
        return True
    def log_probability(self,indices):
        if not len(indices):return 0.
        if not self.allowed(indices):return -np.inf
        if self.kernel is None:
            b=self.b;fac=cho_factor(b@b.T,lower=True,check_finite=False)
            k=b.T@cho_solve(fac,b,check_finite=False)
            self.kernel=(k+k.T)*.5
        a=self.kernel[np.ix_(indices,indices)]
        sign,logdet=np.linalg.slogdet(a)
        if sign<=0 or not np.isfinite(logdet) or logdet>1e-8:raise ArithmeticError("Invalid inclusion determinant for an acyclic path")
        return min(0.,float(logdet))

def adjacency(road):
    h,w=road.shape
    neighbors={}
    for pos0 in np.flatnonzero(road):
        pos=int(pos0);y,x=divmod(pos,w)
        neighbors[pos]=tuple(ny*w+nx for nx,ny in ((x,y-1),(x+1,y),(x,y+1),(x-1,y))
                             if 0<=nx<w and 0<=ny<h and road[ny,nx])
    return neighbors

def choose_type(readings):
    choices=[(d,i) for i,d in enumerate(readings) if d is not None and d>0]
    return min(choices)[1] if choices else None

def enumerate_paths(adj,free_by_cell,transfer,pos,ends,length,limit_nodes=4096,limit_paths=128):
    """Return a complete single-occurrence physical path list or abandon the whole list."""
    stations=set(map(int,ends));queue=deque(stations)
    low={v:0 for v in stations}
    while queue:
        v=queue.popleft()
        for u in adj[v]:
            if u not in low:low[u]=low[v]+1;queue.append(u)
    path=[pos];seen={pos};answers=[];expanded=cycles=0
    class Limit(Exception):pass
    def visit(v,steps):
        nonlocal expanded,cycles
        expanded+=1
        if expanded>limit_nodes:raise Limit("prefix_cap")
        if low.get(v,length+1)>length-steps:return
        if v in stations:
            if steps==length:
                ids=tuple(free_by_cell[c] for c in path if c in free_by_cell)
                if transfer.allowed(ids):
                    answers.append((tuple(path),ids))
                    if len(answers)>limit_paths:raise Limit("path_cap")
                else:cycles+=1
            return
        if steps==length:return
        for u in adj[v]:
            if u not in seen:
                seen.add(u);path.append(u);visit(u,steps+1);path.pop();seen.remove(u)
    try:visit(pos,0)
    except Limit as e:return None,dict(search=str(e),expanded=expanded,cycles=cycles,paths=None)
    return answers,dict(search="complete",expanded=expanded,cycles=cycles,paths=len(answers))
