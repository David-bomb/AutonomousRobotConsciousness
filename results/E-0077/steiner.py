"""First physical edges on optimal two- and three-terminal connections."""
from collections import OrderedDict
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from policy import edges, OFFSETS


def first_steps(dp, dt, dl, neighbors, prices, pos, target):
    """neighbors[i] is the distance row for physical neighbor i of pos."""
    independent=np.zeros(len(prices),bool)
    if pos==target or not np.isfinite(dp[target]):
        return independent,independent.copy(),None,0
    independent=prices+neighbors[:,target]==dp[target]
    if dl is None or not np.isfinite(dl[pos]):
        return independent,independent.copy(),None,0
    total=dp+dt+dl
    value=total.min()
    meeting=np.flatnonzero(total==value)
    joint=independent.copy() if np.any(meeting==pos) else np.zeros(len(prices),bool)
    branch=meeting[meeting!=pos]
    if len(branch):
        joint |= np.any(prices[:,None]+neighbors[:,branch]==dp[branch],axis=1)
    return independent,joint,int(value),len(meeting)


class Grid:
    def __init__(self,memory,goal,flat):
        height,width=len(memory),len(memory[0])
        self.width=width
        cells=np.frombuffer("".join(memory).encode(),np.uint8)
        unknown=cells==ord("?")
        unknown[goal]=False
        wall=cells==ord("#")
        a,b,side_x,side_y=edges(height,width)
        good=~(wall[a]|wall[b]|wall[side_x]|wall[side_y])
        a,b,side_x,side_y=(v[good] for v in (a,b,side_x,side_y))
        diagonal=(a%width!=b%width)&(a//width!=b//width)
        price=np.full(len(a),10,dtype=np.int32)
        if not flat:
            price += 3*unknown[a]+3*unknown[b]
            price += diagonal*(2*unknown[side_x]+2*unknown[side_y])
        n=len(cells)
        self.graph=csr_matrix((price,(a,b)),shape=(n,n))
        self.rows=OrderedDict()
        self.sites=np.r_[goal,np.flatnonzero(cells==ord("F")),np.flatnonzero(cells==ord("R"))]
        self.end=np.full((n,8),-1,np.int32)
        self.price=np.zeros((n,8),np.int32)
        for i,(dx,dy) in enumerate(OFFSETS):
            sel=(b%width-a%width==dx)&(b//width-a//width==dy)
            self.end[a[sel],i]=b[sel]
            self.price[a[sel],i]=price[sel]

    def distance_rows(self,indices):
        missing=sorted({int(i) for i in indices if i not in self.rows})
        if missing:
            for i,v in zip(missing,dijkstra(self.graph,directed=False,indices=missing)):
                self.rows[i]=v
        answer=[self.rows[i] for i in indices]
        for i in indices:self.rows.move_to_end(i)
        while len(self.rows)>32:self.rows.popitem(last=False)
        return answer

    def extra(self,p,t):
        w=self.width
        def cheb(i,j):return max(abs(i%w-j%w),abs(i//w-j//w))
        def key(i):
            d,e=cheb(i,p),cheb(i,t)
            return d+e,max(d,e),i
        return min((int(i) for i in self.sites if i!=p and i!=t),key=key,default=None)

    def proposals(self,p,t):
        l=self.extra(p,t)
        ids=np.flatnonzero(self.end[p]>=0)
        q=self.end[p,ids]
        indices=[p,t,*q]+([] if l is None else [l])
        rows=self.distance_rows(indices)
        neighbor=np.array(rows[2:2+len(q)]).reshape(len(q),self.graph.shape[0])
        first,best,cost,meet=first_steps(rows[0],rows[1],None if l is None else rows[-1],
                                          neighbor,self.price[p,ids],p,t)
        masks=np.zeros((2,8),bool)
        masks[0,ids]=first;masks[1,ids]=best
        return masks,l,cost,meet


@lru_cache(maxsize=4)
def grid(memory,goal,flat=False):
    return Grid(memory,goal,flat)
