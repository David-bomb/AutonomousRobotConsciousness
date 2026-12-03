"""Condition uniform spanning trees on the public forest and the measured length to a unique F."""
from collections import deque
from functools import lru_cache
import numpy as np


class Unsupported(Exception):
    pass


def traverse(graph, root):
    distance={root:0};first={root:0};queue=deque([root])
    while queue:
        p=queue.popleft()
        for q in graph[p]:
            if q in distance:continue
            distance[q]=distance[p]+1;first[q]=(q-p if p==root else first[p]);queue.append(q)
    return distance,first


class Forest:
    def __init__(self, raw, w, h, goal):
        self.w=w
        raw=bytearray(raw);raw[goal]=ord("B")
        self.fuels=[i for i,c in enumerate(raw) if c==ord("F")]
        self.fixed={}
        for y in range(h):
            for x in range(w):
                p=y*w+x;seen=raw[p] not in b"#?"
                if x in (0,w-1) or y in (0,h-1) or x%2==y%2==0:
                    if seen:raise Unsupported("outside pure-tree family")
                elif x%2 and y%2:
                    if raw[p]==ord("#"):raise Unsupported("blocked lattice centre")
                    self.fixed[p]=[]
        potential=[]
        for p in tuple(self.fixed):
            for delta in (1,w):
                q=p+2*delta
                if q not in self.fixed or delta==1 and p//w!=q//w:continue
                m=p+delta
                if raw[m]==ord("?"):potential.append((p,q,m))
                elif raw[m]!=ord("#"):
                    self.fixed[m]=[p,q];self.fixed[p].append(m);self.fixed[q].append(m)
        self.component={};self.components=0
        for p in self.fixed:
            if p in self.component:continue
            nodes=traverse(self.fixed,p)[0]
            if sum(len(self.fixed[q]) for q in nodes)!=2*(len(nodes)-1):raise Unsupported("revealed cycle")
            for q in nodes:self.component[q]=self.components
            self.components+=1
        self.edges=[];self.arcs=[[] for _ in range(self.components)]
        self.optimistic={p:ns.copy() for p,ns in self.fixed.items()}
        for a,b,m in potential:
            ca,cb=self.component[a],self.component[b]
            if ca==cb:continue
            e=len(self.edges);self.edges.append((ca,cb))
            self.arcs[ca].append((a,b,m,e,cb));self.arcs[cb].append((b,a,m,e,ca))
            self.optimistic[m]=[a,b];self.optimistic[a].append(m);self.optimistic[b].append(m)
        if len(traverse(self.optimistic,p)[0])!=len(self.optimistic):raise Unsupported("disconnected possible roads")

    def paths(self,p,target,length,cap):
        lower=traverse(self.optimistic,target)[0];goal=self.component[target];paths=[];calls=0
        dir_index={-self.w:0,1:1,self.w:2,-1:3}
        @lru_cache(None)
        def inside(a):return traverse(self.fixed,a)
        def walk(u,depth,visited,edges,first):
            nonlocal calls
            calls+=1
            if calls>100000 or len(paths)>cap:raise Unsupported("enumeration limit")
            if depth+lower[u]>length or (depth+lower[u]-length)%2:return
            d,f=inside(u);c=self.component[u]
            if c==goal:
                if depth+d[target]==length:
                    direction=first or f[target]
                    if direction:paths.append((dir_index[direction],edges))
                return
            for a,b,m,e,cb in self.arcs[c]:
                if cb in visited:continue
                n=depth+d[a]+2
                if n+lower[b]>length:continue
                walk(b,n,visited|{cb},edges+(e,),first or f[a] or m-a)
        walk(p,0,{self.component[p]},(),0)
        if len(paths)>cap:raise Unsupported("too many exact paths")
        return paths

    def masses(self,paths):
        involved=sorted({e for _,es in paths for e in es})
        if not involved:return np.ones(len(paths))
        edge=np.asarray(self.edges);n=self.components
        lap=np.zeros((n,n));a,b=edge.T
        np.add.at(lap,(a,a),1);np.add.at(lap,(b,b),1)
        np.add.at(lap,(a,b),-1);np.add.at(lap,(b,a),-1)
        inverse=np.zeros_like(lap)
        inverse[:-1,:-1]=np.linalg.solve(lap[:-1,:-1],np.eye(n-1))
        a,b=edge[involved].T
        kernel=inverse[np.ix_(a,a)]-inverse[np.ix_(a,b)]-inverse[np.ix_(b,a)]+inverse[np.ix_(b,b)]
        index={e:j for j,e in enumerate(involved)}
        out=[]
        for _,es in paths:
            ids=[index[e] for e in es]
            value=np.linalg.det(kernel[np.ix_(ids,ids)]) if ids else 1.
            assert 0<value<=1+1e-7
            out.append(min(value,1.))
        return np.array(out)

    def query(self,p,prev,fd,old,cap=384):
        if p not in self.fixed or prev not in self.fixed or len(self.fuels)!=2:raise Unsupported("missing public floor")
        distances=[traverse(self.optimistic,j)[0] for j in self.fuels]
        ids=[j for j in range(2) if distances[j][p]<=fd]
        if len(ids)!=1:raise Unsupported("nearest fuel not uniquely isolated")
        j=ids[0]
        paths=self.paths(p,self.fuels[j],fd,cap)
        if prev!=p and old is not None and distances[1-j][prev]>old:
            towards=prev-p;delta=(-self.w,1,self.w,-1)
            paths=[(a,es) for a,es in paths if old==fd+(-1 if delta[a]==towards else 1)]
        if not paths:raise Unsupported("no paths at measured length")
        weights=self.masses(paths);choices=np.array([a for a,_ in paths])
        mass=np.bincount(choices,weights,minlength=8);counts=np.bincount(choices,minlength=8)
        assert 0<mass.sum()<=1+1e-7
        return mass,counts
