"""Propagate necessary wall and road facts of the public hard-maze generator."""
from collections import defaultdict

ROAD,WALL,UNKNOWN=map(ord,".#?")
class Conflict(Exception):pass

def fix(grid,p,road):
    expect=ROAD if road else WALL
    if grid[p]==UNKNOWN:
        grid[p]=expect;return 1
    if (grid[p]!=WALL)!=road:raise Conflict
    return 0

def stamps(w,h):
    data=[]
    for y in range(3,h-3,4):
        for x in range(3,w-3,4):
            core=tuple((y+j)*w+x+i for j in (-1,0,1) for i in (-1,0,1))
            corners=tuple((y+j)*w+x+i for j in (-1,1) for i in (-1,1))
            data.append((core,corners))
    return data

def room_bounds(g,w,h):
    rooms=stamps(w,h);quota=min(len(rooms),w*h//110)
    covered=set();status=[]
    for core,corners in rooms:
        covered.update(corners)
        active=any(g[p] not in (UNKNOWN,WALL) for p in corners)
        excluded=any(g[p]==WALL for p in core)
        if active and excluded:raise Conflict
        status.append(1 if active else -1 if excluded else 0)
    on=status.count(1);free=status.count(0)
    if on>quota or on+free<quota:raise Conflict
    for (core,corners),s in zip(rooms,status):
        if not s and (on==quota or on+free==quota):s=-1 if on==quota else 1
        if s:
            for p in (core if s==1 else corners):fix(g,p,s==1)
    for y in range(2,h-1,2):
        for x in range(2,w-1,2):
            p=y*w+x
            if p not in covered:fix(g,p,False)

def loop_bounds(g,w,h):
    for y in range(2,h-1,2):
        for x in range(2,w-1,2):
            p=y*w+x
            if g[p]==WALL:continue
            pairs=[pair for pair in ((p-1,p+1),(p-w,p+w)) if all(g[q]!=WALL for q in pair)]
            if not pairs:fix(g,p,False)
            elif len(pairs)==1 and g[p]!=UNKNOWN:
                for q in pairs[0]:fix(g,q,True)

def spanning(g,w,h,pure):
    nodes=[y*w+x for y in range(1,h-1,2) for x in range(1,w-1,2)]
    groups={s:s for s in nodes};edges=[];adj=defaultdict(list)
    def root(x):
        while groups[x]!=x:groups[x]=groups[groups[x]];x=groups[x]
        return x
    for x in nodes:
        for y in (x+2,x+2*w):
            if y not in groups or (y==x+2 and x//w!=y//w):continue
            d=(x+y)//2;edges.append((x,y,d))
            if g[d] not in (UNKNOWN,WALL):
                a,b=root(x),root(y)
                if a==b and pure:raise Conflict
                groups[a]=b
    for x,y,d in edges:
        if pure and g[d]==UNKNOWN and root(x)==root(y):fix(g,d,False)
        if g[d]!=WALL:adj[x].append((y,d));adj[y].append((x,d))
    low={};index={}
    def visit(x,prior):
        index[x]=low[x]=len(index)
        for y,d in adj[x]:
            if y==prior:continue
            if y not in index:
                visit(y,x);low[x]=min(low[x],low[y])
                if low[y]>index[x]:fix(g,d,True)
            else:low[x]=min(low[x],index[y])
    visit(nodes[0],None)
    if len(index)!=len(nodes):raise Conflict

def infer(memory,w,h,goal,family):
    assert w%2 and h%2 and family in ("tree","loops","rooms")
    g=bytearray(memory);g[goal]=ord("B")
    try:
        for y in range(h):
            for x in range(w):
                p=y*w+x
                if x in (0,w-1) or y in (0,h-1):fix(g,p,False)
                elif y%2 and x%2:fix(g,p,True)
                elif not(y%2 or x%2) and family=="tree":fix(g,p,False)
        while True:
            before=g.count(UNKNOWN)
            if family=="rooms":room_bounds(g,w,h)
            elif family=="loops":loop_bounds(g,w,h)
            spanning(g,w,h,family=="tree")
            if g.count(UNKNOWN)==before:return bytes(g)
    except Conflict:return None
