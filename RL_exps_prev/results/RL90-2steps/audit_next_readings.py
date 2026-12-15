"""Exhaust independent small-board completions and compare the public next-gauge support."""
from collections import Counter, defaultdict, deque
import ctypes as ct
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random

BASE = Path(__file__).resolve().parent / "survey"
DIRS = ((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def neighbours(flat, w, p):
    x, y = p%w, p//w
    for dx, dy in DIRS:
        if all(flat[(y+b)*w+x+a] != "#" for a,b in ((dx,dy),(dx,0),(0,dy))):
            yield (y+dy)*w+x+dx


def distances(flat, w, tile):
    queue = deque(i for i,c in enumerate(flat) if c==tile)
    dist = {i:0 for i in queue}
    while queue:
        p = queue.popleft()
        for q in neighbours(flat, w, p):
            if q not in dist:
                dist[q] = dist[p]+1
                queue.append(q)
    return dist


def main():
    lib = BASE / "next_readings.dll"
    fn = ct.CDLL(str(lib)).next_readings
    fn.argtypes = [ct.c_char_p]+[ct.c_int]*10+[ct.POINTER(ct.c_int)]
    fn.restype = ct.c_int
    rng = random.Random(29113118)
    counts = Counter()
    while counts["templates"] < 30:
        w = 7
        cells = [y*w+x for y in range(1,w-1) for x in range(1,w-1)]
        tiles = ["#"]*(w*w)
        for cell in cells:
            tiles[cell] = "." if rng.random()>.20 else "#"
        sites = rng.sample(cells, 6)
        for p,c in zip(sites, "FFRRBA"):
            tiles[p]=c
        goal, pos = sites[-2:]
        legal = list(neighbours(tiles,w,pos))
        if not legal:
            continue
        prev = rng.choice(legal)
        x,y=pos%w,pos//w
        unseen = [p for p in cells if p not in sites and max(abs(p%w-x),abs(p//w-y))>1]
        if len(unseen)<6:
            continue
        unknown = rng.sample(unseen,6)
        mem = list(tiles)
        for p in unknown:
            mem[p]="?"
        # The goal position is public even if its cell has never been in a visible window.
        if goal not in legal and goal!=pos:
            mem[goal]="?"
        observed = "".join(mem).encode()
        cases = defaultdict(lambda: [set(),set()])
        for assignment in product(".#",repeat=len(unknown)):
            actual=tiles.copy()
            for p,c in zip(unknown,assignment):
                actual[p]=c
            f,r,b=[distances(actual,w,c) for c in "FRB"]
            if not all(pos in d for d in (f,r,b)):
                continue
            counts["completions"]+=1
            for q in legal+[pos]:
                key = (q,f[pos],r[pos],f[prev],r[prev])
                cases[key][0].add(f[q]);cases[key][1].add(r[q])
                out=(ct.c_int*3)()
                assert fn("".join(actual).encode(),w,w,pos,prev,q,goal,*key[1:],out)
                assert tuple(out)==(1<<(1+f[q]-f[pos]),1<<(1+r[q]-r[pos]),b[q])
                counts["complete_tests"]+=1
        if not cases:
            continue
        for (q,fd,rd,pf,pr),truth in cases.items():
            out=(ct.c_int*3)()
            assert fn(observed,w,w,pos,prev,q,goal,fd,rd,pf,pr,out)
            for k,n in enumerate((fd,rd)):
                predicted={n+i-1 for i in range(3) if out[k] & (1<<i)}
                assert truth[k] <= predicted, (observed, q, truth[k], predicted)
                counts["partial_range_tests"]+=1
                counts["exact_partial_ranges"]+=truth[k]==predicted
        counts["templates"]+=1
    out=dict(counts=counts,native=sha256(lib.read_bytes()).hexdigest(),
             source=sha256((BASE/"next_readings.cpp").read_bytes()).hexdigest())
    (BASE/"next-readings-audit.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(out,flush=True)


if __name__=="__main__":
    main()
