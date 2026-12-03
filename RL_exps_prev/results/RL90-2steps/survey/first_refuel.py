"""A necessary public condition on any trajectory since its most recent fuel entry."""
from collections import deque
from functools import lru_cache

STEPS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
FAR=10000


@lru_cache(1024)
def last_fuel_distances(memory):
    w,h=len(memory[0]),len(memory)
    stations=[y*w+x for y,row in enumerate(memory) if "F" in row for x,c in enumerate(row)
              if c=="F" and all("?" not in memory[j][x-1:x+2] for j in range(y-1,y+2))]
    if not stations:return {}
    centres=set()
    for y in range(1,h-1):
        for x in range(1,w-1):
            if memory[y][x] in "?#":continue
            if any("?" in memory[j][x-1:x+2] for j in range(y-1,y+2)):continue
            p=y*w+x;centres.add(p)
    dist={p:0 for p in stations};q=deque(stations)
    while q:
        p=q.popleft();y,x=divmod(p,w)
        for dx,dy in STEPS:
            n=p+dx+w*dy
            if n not in centres or n in dist:continue
            if dx and dy and (memory[y][x+dx] in "?#" or memory[y+dy][x] in "?#"):continue
            dist[n]=dist[p]+1;q.append(n)
    return dist


@lru_cache(2048)
def no_prior_fuel(memory,position,fuel):
    return last_fuel_distances(memory).get(position[1]*len(memory[0])+position[0],FAR)>100-fuel


def mandatory(v):
    from fuel_gate import gate
    return no_prior_fuel(v.memory,v.position,v.fuel) or gate(v,1,True)
