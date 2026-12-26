"""Bounded inverse observations from a single public BlindView."""
from functools import lru_cache
from itertools import product
import numpy as np

from policy import MOVES, OFFSETS


def cell(mem,x,y):
    return mem[y][x] if 0<=y<len(mem) and 0<=x<len(mem[0]) else "#"


def legal_moves(mem,x,y):
    return np.array(["#" not in (cell(mem,x+dx,y),cell(mem,x,y+dy),cell(mem,x+dx,y+dy))
                     for dx,dy in (m.value for m in MOVES)])


@lru_cache(maxsize=256)
def stations(memory):
    return tuple(np.argwhere(np.array([list(r) for r in memory])==s)[:,::-1] for s in "FR")


def lower(pos,sites):
    return int(np.abs(sites-pos).max(1).min()) if len(sites) else None


def compatible(now,least):
    if now is None:
        return () if least==0 else (None,)
    if least is None:
        return ()
    if least==0:
        return (0,) if now<=1 else ()
    return tuple(v for v in (now-1,now,now+1) if v>=least)


def previous_memories(memory,p,q):
    x,y = p
    active = [(i,j) for j in range(max(0,y-1),min(len(memory),y+2))
              for i in range(max(0,x-1),min(len(memory[0]),x+2))
              if max(abs(i-q[0]),abs(j-q[1]))>1 and memory[j][i] not in "FR"]
    options = [memory]
    for parity in (None,0,1):
        rows = [list(row) for row in memory]
        for i,j in active:
            if parity is None or (i+j)%2==parity:
                rows[j][i] = "?"
        m = tuple(map("".join,rows))
        if m not in options:
            options.append(m)
    return tuple(options)


# 7 motion features, 10 local features, 6 features for each service.
WIDTH = 29


@lru_cache(maxsize=256)
def geometry(memory,pos,goal):
    x,y = pos
    gx,gy = goal
    distance = max(abs(gx-x),abs(gy-y))
    legal = legal_moves(memory,x,y)
    result = np.zeros((8,WIDTH),np.float32)
    svc = stations(memory)
    for i,move in enumerate(MOVES):
        dx,dy = move.value
        nx,ny = x+dx,y+dy
        result[i,:7] = [legal[i],dx,dy,bool(dx and dy),distance-max(abs(gx-nx),abs(gy-ny)),
                        (dx*(gx-x)+dy*(gy-y))/max(1,abs(gx-x)+abs(gy-y)),min(distance,40)/40]
        for j,radius in enumerate((2,3,4)):
            c = cell(memory,x+radius*dx,y+radius*dy)
            result[i,7+3*j:10+3*j] = [c not in "?#",c=="#",c=="?"]
        result[i,16] = sum(cell(memory,xx,yy)=="?" for xx in range(nx-1,nx+2) for yy in range(ny-1,ny+2))/9
        for k,locations in enumerate(svc):
            least = lower(pos,locations)
            if least is not None:
                off = 17 + 6*k
                result[i,off] = 1.
                result[i,off+2] = min(least,64)/64
                result[i,off+4] = least-lower((nx,ny),locations)
    return result


def features(memory,pos,goal,pairs):
    data = np.repeat(geometry(memory,pos,goal)[None],len(pairs),axis=0)
    for k in range(2):
        off = 17+6*k
        least = lower(pos,stations(memory)[k])
        for j,pair in enumerate(pairs):
            d = pair[k]
            data[j,:,off+1] = -1 if d is None else min(d,64)/64
            data[j,:,off+3] = 0 if d is None or least is None else min(d-least,32)/32
            data[j,:,off+5] = 0 if d is None else 1/(1+d)
    return data


def reweight(p):
    adjusted = .85*np.asarray(p,np.float64)+.15/8
    return adjusted/adjusted.sum()


def posterior(v,chooser):
    """Return both posteriors over signs with exactly the same masks and support."""
    if not v.moved or v.last_move is None:
        return None
    x,y = v.position
    dx,dy = v.last_move.value
    q = x-dx,y-dy
    goal = x+v.dx,y+v.dy
    masks = previous_memories(v.memory,v.position,q)
    sensors = (v.fuel_distance,v.repair_distance)
    opts = [compatible(d,lower(q,locs)) for d,locs in zip(sensors,stations(v.memory))]
    pairs = tuple(product(*opts))
    if not pairs:
        return None
    xx = np.concatenate([features(m,q,goal,pairs) for m in masks])
    likelihood = chooser(xx,MOVES.index(v.last_move))
    weights = reweight(likelihood).reshape(len(masks),len(pairs)).sum(0)
    probs = np.zeros((2,2,3),float)
    for j,pair in enumerate(pairs):
        for k,d in enumerate(sensors):
            if d is not None:
                direction = pair[k]-d+1
                probs[0,k,direction] += 1/len(pairs)
                probs[1,k,direction] += weights[j]
    return masks,pairs,probs
