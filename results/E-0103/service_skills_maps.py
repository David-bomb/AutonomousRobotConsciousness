"""Новые геометрии E-0103. Источники для исключения дублей перечислены явно."""
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path
import json
import random
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "service-skills-v1"
sys.path[:0] = [str(ROOT.parents[1]), str(ROOT.parent/"E-0018/audit")]
from maze.grid import destination
from maze.interface import Move
from audit_splits import shape

TYPES = ("through","return","both-through","both-return","skip")
BANDS = ((1,4),(5,8),(9,14),(15,24))
COUNTS = {"train":50, "validation":10}
SEED = 1031213
MOVES = tuple(Move)
SOURCES = ("E-0093/data/train.jsonl", "E-0095/data/train.jsonl", "E-0095/data/stage.jsonl",
           "E-0018/data/dev.jsonl","E-0103/train-pools.json", "E-0103/family-frontier/train.json",
           "E-0103/family-frontier/probe.json","E-0103/service-bridge/train.json",
           "E-0103/service-stage/probes.json","E-0103/service-goal-holdout/train.json",
           "E-0103/service-goal-holdout/probe.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def freeze(path,obj):
    data = (json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f"Different content at {path}, use a new version")
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as f:
            f.write(data)


def reserved():
    checked, known, source = {}, set(), {}
    for rel in SOURCES:
        path = ROOT.parent / rel
        source[rel] = digest(path)
        rows = (map(json.loads,path.read_bytes().splitlines()) if rel.endswith(".jsonl")
                else (x for v in read(path).values() for x in v))
        for x in rows:
            key = tuple(s.translate(str.maketrans("ABFR","....")) for s in x["grid"])
            if key not in checked:
                checked[key] = shape(key)
            known.add(checked[key])
    return known, source


def graph(grid):
    return {(x,y):[n for m in MOVES if (n:=destination(grid,(x,y),m)) is not None]
            for y,line in enumerate(grid) for x,ch in enumerate(line) if ch!="#"}


def bfs(edges,origin,blocked=()):
    q = deque([origin])
    distances, before = {origin:0},{origin:None}
    while q:
        u=q.popleft()
        for v in edges[u]:
            if v not in distances and v not in blocked:
                q.append(v)
                distances[v],before[v]=distances[u]+1,u
    return distances,before


def path(before,point):
    seq=[point]
    while before[seq[-1]] is not None:
        seq.append(before[seq[-1]])
    return seq[::-1]


def carve(rng,band):
    # Random spanning tree, then independent connections and occasional wider junctions.
    lo,hi = ((3,5),(4,7),(6,10),(8,15))[band]
    w,h = rng.randint(lo,hi),rng.randint(lo,hi)
    gap = rng.choice((2,2,2,3)) if band>0 else 2
    width,height = (w-1)*gap+3,(h-1)*gap+3
    cells = [["#"]*width for _ in range(height)]
    points=[(1+i*gap,1+j*gap) for i in range(w) for j in range(h)]
    root={p:p for p in points}
    def find(p):
        while root[p]!=p:
            root[p]=root[root[p]]
            p=root[p]
        return p
    links = [(p,(p[0]+dx,p[1]+dy)) for p in points for dx,dy in ((gap,0),(0,gap))
             if (p[0]+dx,p[1]+dy) in root]
    rng.shuffle(links)
    braid=rng.choice((.07,.15,.25,.35))
    for p,q in links:
        a,b=find(p),find(q)
        if a==b and rng.random()>=braid: continue
        root[a]=b
        x,y=p
        for t in range(gap+1):
            cells[y+t*(p[0]==q[0])][x+t*(p[1]==q[1])]="."
    if band and rng.random()<.65:
        for x,y in rng.sample(points,max(1,len(points)//12)):
            for dy in (0,1):
                for dx in (0,1):
                    if x+dx<width-1 and y+dy<height-1:
                        cells[y+dy][x+dx]="."
    # Allow one-cell tips as well as deep branches on the coarse lattice.
    for x,y in points:
        degree=sum(cells[y+dy][x+dx]=="." for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))
        if degree==1 and rng.random()<.48:
            cells[y][x]="#"
    return ["".join(z) for z in cells]


def cardinal(a,b):
    dx,dy=b[0]-a[0],b[1]-a[1]
    return (0 if dx>0 else 2) if abs(dx)>abs(dy) else (1 if dy>0 else 3)


def orient(grid,a,b,s,heading,side,route):
    dx,dy=b[0]-a[0],b[1]-a[1]
    cross=dx*(s[1]-a[1])-dy*(s[0]-a[0])
    if not cross or abs(dx)==abs(dy): return
    if (cross>0)!=side:
        grid=grid[::-1]
        a,b=((x,len(grid)-1-y) for x,y in (a,b))
        route=[(x,len(grid)-1-y) for x,y in route]
    for _ in range((heading-cardinal(a,b))%4):
        route=[(len(grid)-1-y,x) for x,y in route]
        grid=["".join(cs) for cs in zip(*reversed(grid))]
    codes={m.value:str(i) for i,m in enumerate(MOVES)}
    return grid,"".join(codes[v[0]-u[0],v[1]-u[1]] for u,v in zip(route,route[1:]))


def proposal(rng,kind,band,index,heading,side,first):
    grid=carve(rng,band)
    edges=graph(grid)
    points=list(edges)
    lo,hi=BANDS[band]
    low_d,high_d=((4,12),(9,23),(15,36),(25,57))[band]
    pair=kind.startswith("both")
    spur=kind.endswith("return") or (kind=="skip" and (index+index//4+index//8+band)%2==0)
    two_spurs=kind=="both-return" and (index//2)%2==1
    leaves=[v for v in edges if len(edges[v])==1]
    for _ in range(13):
        a=rng.choice(points)
        da,pa=bfs(edges,a)
        options=[v for v in points if low_d<=da[v]<=high_d]
        if not options: continue
        b=rng.choice(options)
        db,pb=bfs(edges,b)
        d=da[b]
        off=[v for v in points if da[v]+db[v]>d]
        pool = leaves if spur else off
        mid=[v for v in pool if da[v]<=d-2 and (1 if two_spurs else lo)<=da[v]+db[v]-d<=hi]
        rng.shuffle(mid)
        for turn in mid[:12]:
            left=path(pa,turn)
            right=path(pb,turn)[::-1]
            via=left+right[1:]
            if not spur and len(set(via))!=len(via): continue
            if two_spurs:
                dt,pt=bfs(edges,turn)
                choices=[v for v in leaves if v not in (turn,a,b) and da[turn]+dt[v]<=d-2 and
                         lo<=da[turn]+dt[v]+db[v]-d<=hi]
                if not choices: continue
                second=rng.choice(choices)
                via=left+path(pt,second)[1:]+path(pb,second)[-2::-1]
                intended=[turn,second]
            elif pair:
                choices=[v for v in left[1:-1] if da[v]+db[v]>d and (not spur or v in right)]
                if not choices: continue
                intended=[rng.choice(choices),turn]
            else:
                intended=[turn]
            if b in via[:-1] or a in via[1:] and not spur: continue
            if len(via)>100: continue
            order = first+("R" if first=="F" else "F")
            used=dict(zip(intended,order))
            other=[v for v in off if v not in via]
            if not pair:
                if not other: continue
                used[rng.choice(other)]=order[1]
            needs="" if kind=="skip" else order[:len(intended)]
            deadlines={s:2 if s=="R" else 1 for s in "FR"}
            valid=True
            for i,ch in enumerate(order):
                period=deadlines[ch]
                if ch in needs:
                    t=via.index(intended[i])
                    slack=rng.randint(0,min(3,d-t-1))
                    if i==0 and pair:
                        # The second station cannot be reached first and still serve the first in time.
                        slack=0
                    value=(t+slack+period-1)//period
                    if period*value>=d: valid=False
                    if i==0 and pair and da[intended[1]]+via.index(intended[1])-t<=period*value: valid=False
                else:
                    length=(d if not needs else len(via)-1)
                    value=rng.randint((length+period-1)//period,100)
                deadlines[ch]=value
            if not valid: continue
            extras=[v for v in other if v not in used]
            rng.shuffle(extras)
            for _ in range(rng.randint(0,band*2)):
                ch=rng.choice("FR")
                late=next((v for v in extras if ch not in needs or da[v]>deadlines[ch]*(1 if ch=="F" else 2)),None)
                if late is None: continue
                used[late]=ch
                extras.remove(late)
            cells=list(map(list,grid))
            for (x,y),symbol in {a:"A",b:"B",**used}.items():
                cells[y][x]=symbol
            route=via if needs else path(pa,b)
            result=orient(["".join(line) for line in cells],a,b,intended[0],heading,side,route)
            if result is None: continue
            return dict(grid=result[0],witness=result[1],fuel=deadlines["F"],health=deadlines["R"],required=needs,
                        shortest=d,feasible_length=(len(via)-1 if needs else d),
                        topology=("two-spurs" if two_spurs else "spur" if spur else "through"),
                        heading=heading,side=int(side),first_site=first)


def identity(x):
    return sha256(json.dumps([x["grid"],x["fuel"],x["health"]],separators=(",",":")).encode()).hexdigest()


def build():
    known,source=reserved()
    counts=Counter()
    # Fix the independent validation layouts before sampling training.
    banks, witnesses = {}, {}
    for split in ("validation","train"):
        bank={kind:[] for kind in TYPES}
        for band in range(4):
            for j,kind in enumerate(TYPES):
                for i in range(COUNTS[split]):
                    rng=random.Random(f"{SEED}/{split}/{kind}/{band}/{i}")
                    first="FR"[(i+i//4+band+j)%2]
                    heading=(i+band+j)%4
                    right=bool((i+i//2+i//8+band+j)%2)
                    for attempt in range(1000):
                        x=proposal(rng,kind,band,i,heading,right,first)
                        if not x:
                            counts["unsuitable_layout"]+=1
                            continue
                        geometry=shape(x["grid"])
                        if geometry in known:
                            counts["geometry_collision"]+=1
                            continue
                        known.add(geometry)
                        break
                    else: raise RuntimeError((split,kind,band,i))
                    key=identity(x)
                    witnesses[key]=x.pop("witness")
                    row=dict(name=f"svc1-{split}-{kind}-{band+1}-{i+1:02d}",task_id=key,geometry=geometry,
                             family="svc1-"+kind,stage=6,group=j,band=band+1,index=i,**x)
                    bank[kind].append(row)
                print(split,band+1,kind,flush=True)
        banks[split]=bank
    return banks,witnesses,dict(seed=SEED,source=source,rejected=dict(counts),bands=BANDS,counts=COUNTS)


if __name__=="__main__":
    banks,witnesses,meta=build()
    for split,bank in banks.items():
        freeze(OUT/(split+".json"),bank)
    freeze(OUT/"witnesses.json",witnesses)
    freeze(OUT/"generation.json",dict(meta,code=digest(Path(__file__))))
    print(meta["rejected"])
