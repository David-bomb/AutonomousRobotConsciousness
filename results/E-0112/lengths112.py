"""Independent unit-time BFS on the public train grids. No maze, learner, A*, numerical package or code from reports."""
from scope112 import *
import collections,zlib,math
from collections import Counter,deque
CHECK=X/'checks/training-minima'/digest(Path(__file__))[:10]
def curriculum():
    p=X/'layout'
    v=read(p/'verified.json')
    require(v['registration']==digest(p/'registration.json'),'layout registration')
    a,b=[(p/arm/'data.z').read_bytes() for arm in 'AB']
    require(a==b and sha(a)==v['encoded'],'unaligned inputs')
    raw=zlib.decompress(a)
    require(sha(raw)==v['raw'],'payload')
    return json.loads(raw)
def tables(layout):
    return {'base':layout['base'],'family':layout['family'],**{k:layout['extra'][k] for k in ('rotations','service-bridge','obstacle-bridge')}}
def geometry(r):
    return sha(pack((r['grid'],r['fuel'],r['health'])))
class Arena:
    def __init__(self,r):
        self.row=r
        g=r['grid'];self.w=w=len(g[0]);self.h=h=len(g);self.n=w*h
        require('train'in r['name']and min(w,h)>0 and all(len(a)==w and not set(a)-set('.#ABFR')for a in g),'grid')
        self.p=p=w+2
        wall='#'*p
        self.map=s=wall+''.join('#'+x+'#' for x in g)+wall
        require(s.count('A')==s.count('B')==1,'endpoints')
        self.a=s.index('A');self.b=s.index('B');self.fuel=r['fuel'];self.health=r['health']
        self.limit=8*w*h;self.edges={};self.vis={}
    def moves(self,i):
        ways=self.edges.get(i)
        if ways is not None:return ways
        p=self.p;s=self.map
        a,b,c,d=i-p,i+1,i+p,i-1
        self.edges[i]=ways=tuple(j if s[j]!='#'else i for j in (a,b,c,d,
            a+1 if s[a]!='#' and s[b]!='#'else i, c+1 if s[c]!='#'and s[b]!='#'else i,
            c-1 if s[c]!='#'and s[d]!='#'else i, a-1 if s[a]!='#'and s[d]!='#'else i))
        return ways
    def mask(self,i):
        if i not in self.vis:
            y,x=divmod(i,self.p)
            self.vis[i]=sum(1<<(j*self.w+k)for j in range(max(y-2,0),min(self.h,y+1)) for k in range(max(x-2,0),min(self.w,x+1)))
        return self.vis[i]
    def distance(self):
        seen={self.a};current=[self.a]
        for n in range(1,self.n):
            following=[]
            for pos in current:
                for j in self.moves(pos):
                    if j==self.b:return n
                    if j not in seen:
                        seen.add(j);following.append(j)
            if not following:return None
            current=following
    def least(self,d):
        if d is None:return None
        if d<=min(self.fuel,2*self.health):return d
        # A label gives the number of usable attempts, including the last one.
        # Earlier equal-parity arrivals with no fewer attempts dominate future paths.
        start=self.a;seen=[{start:[(self.fuel,2*self.health)]},{}]
        current=[(start,self.fuel,2*self.health)]
        for n in range(1,self.limit+1):
            nxt=[];phase=n&1;earlier=seen[phase]
            for i,f,h in current:
                for j in set(self.moves(i)):
                    if j==self.b:return n
                    at=self.map[j]if j!=i else '.'
                    nf=100 if at=='F'else f-1
                    nh=200-phase if at=='R'else h-1
                    if nf<=0 or nh<=0:continue
                    labels=earlier.setdefault(j,[])
                    if any(a>=nf and b>=nh for a,b in labels):continue
                    labels.append((nf,nh));nxt.append((j,nf,nh))
            if not nxt:return None
            current=nxt
        return None
def run():
    layout=curriculum()
    spec=dict(script=digest(Path(__file__)),layout=digest(X/'layout/verified.json'),sources=list(tables(layout)),
        method='8-direction grid, no corner cutting, collision consumes time, service only on entry, health phase in BFS, default 8*area horizon, goal first')
    save(CHECK/'registration.json',spec)
    proof={};counts={};differences=[];observed={}
    for pool,d in tables(layout).items():
        stats=Counter()
        for level,data in d.items():
            for r in data:
                key=geometry(r);task=r['task_id']
                if key not in proof:
                    a=Arena(r);distance=a.distance();phys=a.least(distance)
                    proof[key]=(distance,phys)
                direct,real=proof[key]
                require(observed.setdefault(task,key)==key,'physical alias '+task)
                stats.update(rows=1,physical_detour=real!=direct,missing=real==None,different_field=r['shortest']!=direct,
                             reward_distance_mismatch=real!=r['feasible_length'])
                if r['shortest']!=direct or real!=r['feasible_length']:
                    differences.append(dict(pool=pool,task=task,level=level,grid=key,physical=real,direct=direct,
                        geometric_label=r['shortest'],reward_label=r['feasible_length']))
        counts[pool]=stats
        print(utc(),pool,stats,flush=True)
    total=dict(reg=digest(CHECK/'registration.json'),census=counts,physical=len(proof),ids=len(observed),
       lengths=save(CHECK/'lengths.json',proof),identity=save(CHECK/'ids.json',observed),diff=save(CHECK/'deltas.json',differences),delta=len(differences))
    save(CHECK/'report.json',total)
    print(name(CHECK),len(proof),len(observed),'different',len(differences),flush=True)
    require(not differences,'inspect distance fields separately')
    save(CHECK/'verified.json',total)
if __name__=='__main__':run()
