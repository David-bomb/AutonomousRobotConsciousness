"""Short W9 histories reconstructed from this observation and these two prior readings."""
from copy import copy
from functools import lru_cache
import ctypes as ct
import numpy as np
try:
    from .common import HERE,MOVES,Environment,Level,Status,w9
except ImportError:
    from common import HERE,MOVES,Environment,Level,Status,w9

@lru_cache(1)
def native():
    lib=ct.CDLL(str(HERE/"prefixes.dll"))
    lib.prefix_origins.argtypes=[ct.c_char_p,ct.c_char_p]+[ct.c_int]*7+[ct.c_void_p,ct.c_int]
    lib.prefix_origins.restype=ct.c_int
    return lib

def origins(v,flat,limit):
    w,h=len(v.memory[0]),len(v.memory);x,y=v.position;p=y*w+x
    out=np.empty((w*h*(limit+1),2),np.int32)
    n=native().prefix_origins("".join(v.memory).encode(),flat,w,h,p,p+v.dx+w*v.dy,v.fuel,v.health,limit,out.ctypes.data,len(out))
    assert n>=0
    return [((int(a)%w,int(a)//w),int(t)) for a,t in out[:n] if (v.last_move is None)==(t==0)]

class Footprint:
    def __init__(self,v):
        self.v=v;self.cells={};self.target=0
        bits={(x,y):j for j,(x,y) in enumerate(( (x,y) for y,row in enumerate(v.memory) for x,c in enumerate(row) if c not in "?FR"))}
        self.target=(1<<len(bits))-1
        for y in range(1,len(v.memory)-1):
            for x in range(1,len(v.memory[0])-1):
                if v.memory[y][x] in "?#FRB":continue
                window=[(x+i,y+j) for i in (-1,0,1) for j in (-1,0,1)]
                if all(v.memory[j][i]!="?" for i,j in window):
                    self.cells[x,y]=sum(1<<bits[p] for p in window if p in bits)
        self.edges={}
        for x,y in self.cells:
            self.edges[x,y]={a:(x+dx,y+dy) for a,m in enumerate(MOVES) for dx,dy in [m.value]
                if (x+dx,y+dy) in self.cells and v.memory[y][x+dx] not in "?#" and v.memory[y+dy][x] not in "?#"}

    @lru_cache(256)
    def unrestricted(self,a,t):
        v=self.v
        if a not in self.cells:return False
        states={(a,self.cells[a])}
        for step in range(t):
            states={(q,mask|self.cells[q]) for p,mask in states for k,q in self.edges[p].items()
                    if step+1!=t or (q==v.position and v.moved and MOVES[k]==v.last_move)}
            if not states:break
        return (v.position,self.target) in states

def make_world(flat,v):
    w=len(v.memory[0]);grid=tuple(flat[i:i+w].decode() for i in range(0,len(flat),w));p=v.position
    return Environment(Level("public hypothetical grid",grid,p,(p[0]+v.dx,p[1]+v.dy),v.fuel,v.health),health_period=2)

def reconstruct(world,v,old,foot,a,t):
    e=copy(world);e.level=Level("hypothetical origin",world.level.grid,a,world.level.goal,v.fuel+t,v.health+t//2)
    e.reset();pair=(None,None);actions=[]
    for step in range(t):
        view=e.view;direction=w9(view,pair);actions.append(direction)
        q=foot.edges.get(e.position,{}).get(direction)
        if q is None:return None,len(actions)
        if step+1==t and (q!=v.position or MOVES[direction]!=v.last_move):return None,len(actions)
        pair=(view.fuel_distance,view.repair_distance);e.step(MOVES[direction])
        if e.status is not Status.RUNNING:return None,len(actions)
    return ("".join(map(str,actions)) if e.view==v and pair==old else None),len(actions)

def evaluate(flat,v,old,foot,limit=6,max_origins=64):
    # Up to 'limit' steps after a service the replenished gauge is at least 100-limit.
    # The gate therefore guarantees no earlier F/R for any prefix under consideration.
    if max(v.fuel,v.health)>=100-limit:return dict(state="resource-gate",pairs=[],free=[],matches=[],tried=0,policy_steps=0,censored=False)
    candidates=origins(v,flat,limit)
    free=[(a,t) for a,t in candidates if foot.unrestricted(a,t)]
    free.sort(key=lambda z:(z[1],z[0][1],z[0][0]))
    hist=[];checked=free[:max_origins];cost=0
    if checked:
        world=make_world(flat,v)
        for a,t in checked:
            path,used=reconstruct(world,v,old,foot,a,t);cost+=used
            if path is not None:hist.append([list(a),t,path])
    return dict(state="bounded",pairs=[[list(a),t] for a,t in candidates],free=[[list(a),t] for a,t in free],matches=hist,
                tried=len(checked),policy_steps=cost,censored=len(free)>len(checked))
