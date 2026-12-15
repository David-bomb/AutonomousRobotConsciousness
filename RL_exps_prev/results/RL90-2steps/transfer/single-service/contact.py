"""Necessity of a past service visit derived solely from a union of observation windows."""
from collections import deque
from functools import lru_cache
if __package__:
    from .service_runtime import MOVES,coverage,destination,stage
else:
    from shared import MOVES,coverage,destination,stage

@lru_cache(maxsize=256)
def proof_positions(memory,kind):
    h=len(memory);w=len(memory[0])
    evidence={(x,y) for y,row in enumerate(memory) for x,c in enumerate(row) if c not in "?FR"}
    centers={(x,y) for y in range(1,h-1) for x in range(1,w-1)
             if memory[y][x] not in ("?","#",kind) and all("?" not in row[x-1:x+2] for row in memory[y-1:y+2])}
    certain={(x,y) for y,row in enumerate(memory) for x,c in enumerate(row) if c==kind}
    while centers:
        start=centers.pop();component={start};q=deque([start]);seen=set()
        while q:
            p=q.popleft();x,y=p
            seen.update((i,j) for j in range(y-1,y+2) for i in range(x-1,x+2))
            for m in MOVES:
                z=destination(memory,p,m)
                if z in centers:centers.remove(z);component.add(z);q.append(z)
        if not evidence.issubset(seen):certain.update(component)
    return certain

@lru_cache(maxsize=1600)
def phase(v):
    k=stage(v)
    if k:return k
    f,r=coverage(v.memory)
    k="F" if f==9 and r<9 else "R" if r==9 and f<9 else None
    if k and v.position in proof_positions(v.memory,k):return k
    return None
