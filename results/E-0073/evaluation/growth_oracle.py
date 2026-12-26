"""Exact, unconditioned native growth with post-filtered observations on tiny rectangles."""
from collections import defaultdict, deque
from fractions import Fraction as F
from itertools import combinations
from math import comb


class Rectangle:
    def __init__(self,width,height,tail_x=False,tail_y=False):
        if not (width>=1 and height>=1 and width*height<=6):
            raise ValueError("Exact oracle is limited to 1..6 logical vertices")
        self.width=width
        self.height=height
        self.physical_width=2*width-1+int(tail_x)
        self.physical_height=2*height-1+int(tail_y)
        self.n=width*height
        self.edges=[]
        self.neighbors=[[] for _ in range(self.n)]
        self.interior=[]
        for u in range(self.n):
            y,x=divmod(u,width)
            for dx,dy in ((1,0),(0,1)):
                if x+dx>=width or y+dy>=height:
                    continue
                v=u+dx+width*dy
                i=len(self.edges)
                self.edges.append((u,v))
                self.neighbors[u].append((v,i))
                self.neighbors[v].append((u,i))
                if 0<2*x+dx<self.physical_width-1 and 0<2*y+dy<self.physical_height-1:
                    self.interior.append(i)
        self.all_visited=(1<<self.n)-1

    def native(self,alpha,start=None):
        """Forward mass before any observations; every native source index is considered."""
        alpha=F(alpha)
        assert 0<=alpha<=1
        roots=range(self.n) if start is None else [start]
        frontier={((r,),1<<r,0):F(1,len(roots)) for r in roots}
        result=defaultdict(F)
        while frontier:
            nxt=defaultdict(F)
            for (active,visited,edges),mass in frontier.items():
                if visited==self.all_visited:
                    # Each remaining history only removes vertices, of total conditional mass 1.
                    result[edges]+=mass
                    continue
                assert active
                for i,u in enumerate(active):
                    p=mass*((1-alpha)/len(active)+(alpha if i==len(active)-1 else 0))
                    targets=[(v,e) for v,e in self.neighbors[u] if not (visited>>v)&1]
                    if targets:
                        for v,e in targets:
                            nxt[active+(v,),visited|1<<v,edges|1<<e]+=p/len(targets)
                    else:
                        nxt[active[:i]+active[i+1:],visited,edges]+=p
            frontier=nxt
        assert sum(result.values())==1
        assert all(e.bit_count()==self.n-1 for e in result)
        return dict(result)

    def loops(self,trees):
        """Enumerate the optional native .62 gate and each equally likely subset at its true size."""
        result=defaultdict(F)
        for t,mass in trees.items():
            result[t]+=mass*F(19,50)
            free=[e for e in self.interior if not t&(1<<e)]
            for j in range(1,9):
                k=min(j,len(free))
                each=mass*F(31,50*8*comb(len(free),k))
                for subset in combinations(free,k):
                    result[t|sum(1<<e for e in subset)]+=each
        assert sum(result.values())==1
        return dict(result)

    def first(self,topology,start,target):
        """First-direction probabilities with equal splitting of shortest named routes on the physical grid."""
        width=self.physical_width
        adj=defaultdict(list)
        for i,(u,v) in enumerate(self.edges):
            if not (topology>>i)&1:
                continue
            uy,ux=divmod(u,self.width)
            vy,vx=divmod(v,self.width)
            a,b=(2*uy)*width+2*ux,(2*vy)*width+2*vx
            door=(a+b)//2
            for x,y in ((a,door),(door,b)):
                adj[x].append(y)
                adj[y].append(x)
        if start==target:
            return {}
        todo=deque([target])
        dist={target:0}
        routes={target:1}
        while todo:
            u=todo.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v]=dist[u]+1
                    todo.append(v)
                    routes[v]=0
                if dist[v]==dist[u]+1:
                    routes[v]+=routes[u]
        if start not in dist:
            return {}
        return {v:F(routes[v],routes[start]) for v in adj[start] if dist[v]==dist[start]-1}


def compatible(distribution,open_mask,wall_mask):
    assert not (open_mask&wall_mask)
    return {t:p for t,p in distribution.items() if t&open_mask==open_mask and not t&wall_mask}


def normalized(distribution):
    total=sum(distribution.values(),F())
    return {} if not total else {t:p/total for t,p in distribution.items()}


def increment(rect, active, visited, built, mandatory, forbidden, alpha):
    """Enumerate accepted events and native probabilities; required forest supplied separately."""
    selected=mandatory|built
    parent=list(range(rect.n))
    def component(v):
        while parent[v]!=v:
            v=parent[v]
        return v
    for i,(u,v) in enumerate(rect.edges):
        if selected&(1<<i):
            a,b=component(u),component(v)
            if a==b or (forbidden&(1<<i)):
                return []
            parent[b]=a
    choices=[]
    for i,u in enumerate(active):
        pi=(1-alpha)/len(active)+(alpha if i==len(active)-1 else 0)
        targets=[(v,e) for v,e in rect.neighbors[u] if not (visited>>v)&1]
        if not targets:
            choices.append((active[:i]+active[i+1:],visited,built,pi))
        for v,e in targets:
            if forbidden&(1<<e):
                continue
            if (mandatory&(1<<e)) or component(u)!=component(v):
                choices.append((active+(v,),visited|(1<<v),built|(1<<e),pi/len(targets)))
    return choices


def guided_exact(rect,alpha,mandatory,forbidden):
    """Law of the normalized one-step proposal multiplied by its product of survival masses."""
    alpha=F(alpha)
    outcomes=defaultdict(F)
    states={((r,),1<<r,0):F(1,rect.n) for r in range(rect.n)}
    while states:
        new=defaultdict(F)
        for (active,visited,tree),weight in states.items():
            if visited==rect.all_visited:
                if tree&mandatory==mandatory and not tree&forbidden:
                    outcomes[tree]+=weight
                continue
            events=increment(rect,active,visited,tree,mandatory,forbidden,alpha)
            z=sum((e[-1] for e in events),F())
            if z:
                for a,v,t,p in events:
                    q=p/z
                    new[a,v,t]+=weight*z*q
        states=new
    return dict(outcomes)
