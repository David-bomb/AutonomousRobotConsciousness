"""Public connected door segments, approach distances, and return-aware ordering."""
from functools import cache
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from policy import MOVES, OFFSETS, BlindView, edges

N_FEATURES=24
NORMALS=((0,-1),(1,0),(0,1),(-1,0))


@dataclass
class Door:
    u: np.ndarray
    v: np.ndarray
    anchor: int
    direction: int
    first: int


@dataclass
class Scene:
    shape: tuple
    origin: int
    target: int
    goal: int
    component: np.ndarray
    doors: list
    features: np.ndarray
    dist: np.ndarray
    cheb: np.ndarray
    reveal: np.ndarray

    @property
    def active(self):
        return len({d.first for d in self.doors})>=2


def road_graph(shape,passable,centres):
    h,w=shape
    s,e,b1,b2=edges(h,w)
    ok=centres[s]&centres[e]&passable[b1]&passable[b2]
    return csr_matrix((np.ones(int(ok.sum()),dtype=np.uint8),(s[ok],e[ok])),shape=(w*h,w*h))


def scene(view,target):
    if type(view) is not BlindView:
        raise TypeError("expected BlindView")
    h,w=len(view.memory),len(view.memory[0])
    x,y=view.position; goal=(y+view.dy)*w+x+view.dx; pos=y*w+x
    cells=np.frombuffer("".join(view.memory).encode("ascii"),np.uint8).copy()
    cells[goal]=ord("B")
    unknown=cells==ord("?"); wall=cells==ord("#")
    passable=~(unknown|wall)
    centres=passable.copy()
    if target!=goal:
        centres[goal]=False
    g=road_graph((h,w),passable,centres)
    from_pos=dijkstra(g,indices=pos,unweighted=True)
    comp=np.isfinite(from_pos)
    empty=Scene((h,w),pos,target,goal,comp,[],np.empty((0,N_FEATURES),np.float32),np.zeros((1,1)),np.array([]),np.array([]))
    if comp[target]:
        return empty
    tx,ty=target%w,target//w
    public=np.pad(unknown.reshape(h,w),1,constant_values=False)
    groups=[]
    for orient,(dx,dy) in enumerate(NORMALS):
        mask=comp.reshape(h,w)&public[1+dy:1+dy+h,1+dx:1+dx+w]
        structure=np.zeros((3,3),bool)
        if dx:
            structure[:,1]=True
        else:
            structure[1,:]=True
        labels,_=ndimage.label(mask,structure=structure)
        for label,sl in enumerate(ndimage.find_objects(labels),1):
            if sl is None:
                continue
            ys,xs=np.where(labels[sl]==label)
            u=(ys+sl[0].start)*w+xs+sl[1].start
            v=u+dx+w*dy
            rank=from_pos[u]+np.maximum(abs(v%w-tx),abs(v//w-ty))
            j=int(np.argmin(rank));anchor=int(u[j])
            groups.append((float(rank[j]),orient,anchor,u,v))
    groups.sort(key=lambda t:t[:3])
    groups=groups[:4]
    if not groups:
        return empty
    anchors=np.array([p[2] for p in groups])
    distances=dijkstra(g,indices=anchors,unweighted=True)
    costs=np.zeros((len(groups)+1,len(groups)),float)
    costs[:-1]=distances[:,anchors];costs[-1]=from_pos[anchors]
    adjacent=g.getrow(pos).indices
    moves=[(i,(y+dy)*w+x+dx) for i,(dx,dy) in enumerate(OFFSETS) if (0<=x+dx<w and 0<=y+dy<h and (y+dy)*w+x+dx in adjacent)]
    doors=[];features=[];cheb=[];reveal=[]
    locs=[np.flatnonzero(cells==ord(t)) for t in "FR"]
    for i,(_,orient,a,u,v) in enumerate(groups):
        first=min(moves,key=lambda m:(distances[i,m[1]],m[0]))[0]
        doors.append(Door(u,v,a,orient,first))
        ax,ay=a%w,a//w;dx,dy=NORMALS[orient];rx,ry=tx-ax,ty-ay
        direct=max(abs(rx),abs(ry));cheb.append(direct)
        mx,my=OFFSETS[first];nx,ny=x+mx,y+my
        new=bool(unknown.reshape(h,w)[max(0,ny-1):ny+2,max(0,nx-1):nx+2].any());reveal.append(new)
        ys=slice(max(0,ay-2),ay+3);xs=slice(max(0,ax-2),ax+3)
        def nearest(sites):
            return min(40,int(np.min(np.maximum(abs(sites%w-ax),abs(sites//w-ay))))) if len(sites) else 40
        td=[target==goal,cells[target]==ord("F"),cells[target]==ord("R")]
        rd=[view.fuel_distance,view.repair_distance]
        f=[np.log1p(from_pos[a])/4,np.log1p(direct)/4,len(u)/max(h,w),
           (dx*rx+dy*ry)/max(1,direct),(rx*(ax-x)+ry*(ay-y))/max(1,direct*max(abs(ax-x),abs(ay-y))),
           abs(rx)/w,abs(ry)/h,float(dx==0),unknown.mean(),comp.mean(),
           unknown.reshape(h,w)[ys,xs].mean(),wall.reshape(h,w)[ys,xs].mean(),
           (abs(ax-(w-1)/2)+abs(ay-(h-1)/2))/max(h,w),new,
           nearest(locs[0])/40,nearest(locs[1])/40,*td,
           *[min(80,z)/40 if z is not None else -1 for z in rd],
           len(groups)/4,len(locs[0])/max(1,w),len(locs[1])/max(1,h)]
        assert len(f)==N_FEATURES
        features.append(f)
    return Scene((h,w),pos,target,goal,comp,doors,np.array(features,np.float32),costs,np.array(cheb,float),np.array(reveal))


def select(dist,p,s,e,penalty,recursive):
    n=len(p)
    @cache
    def best(origin,mask):
        if not mask:
            return penalty,-1
        scored=[]
        for i in range(n):
            if mask & (1<<i):
                rest=best(i,mask^(1<<i))[0] if recursive else penalty
                scored.append((dist[origin,i]+p[i]*s[i]+(1-p[i])*(e[i]+rest),i))
        return min(scored)
    return best
