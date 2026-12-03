"""Generate independent E-0018 train/dev maps and replay certificates in Diplom."""
import argparse
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import random
import sys


CARDINAL = ((1, 0), (0, 1), (-1, 0), (0, -1))
DIRECTIONS = CARDINAL + ((1, 1), (1, -1), (-1, -1), (-1, 1))
FAMILIES = ("rings", "estuaries", "chambers", "trees", "terraces", "mazes",
            "islands", "caverns", "hubs", "baffles")


def line(roads, a, b):
    """Four-connected raster segment, including endpoints."""
    x, y = a
    dx, dy = b[0] - x, b[1] - y
    sx, sy = (1 if dx >= 0 else -1), (1 if dy >= 0 else -1)
    nx, ny = abs(dx), abs(dy)
    ix = iy = 0
    roads.add((x, y))
    while ix < nx or iy < ny:
        if (2 * ix + 1) * ny < (2 * iy + 1) * nx:
            x += sx
            ix += 1
        else:
            y += sy
            iy += 1
        roads.add((x, y))


def elbow(roads, a, b, rng):
    corner = (a[0], b[1]) if rng.randrange(2) else (b[0], a[1])
    line(roads, a, corner)
    line(roads, corner, b)


def blob(roads, center, rx, ry):
    cx, cy = center
    for y in range(cy - ry, cy + ry + 1):
        for x in range(cx - rx, cx + rx + 1):
            if ((x-cx)/rx)**2 + ((y-cy)/ry)**2 <= 1.03:
                roads.add((x, y))


def rings(w, h, r):
    roads = set()
    box = (0, 0, w-1, h-1)
    while True:
        l, t, u, b = box
        for p, q in (((l, t), (u, t)), ((u, t), (u, b)), ((u, b), (l, b)), ((l, b), (l, t))):
            line(roads, p, q)
        inner = l+r.randint(2, 4), t+r.randint(2, 4), u-r.randint(2, 4), b-r.randint(2, 4)
        il, it, iu, ib = inner
        if iu-il < 3 or ib-it < 2:
            break
        for side in r.sample(range(4), r.choice((1, 2, 2, 3))):
            x, y = r.randint(il, iu), r.randint(it, ib)
            p, q = (((x, t), (x, it)), ((u, y), (iu, y)),
                    ((x, b), (x, ib)), ((l, y), (il, y)))[side]
            line(roads, p, q)
        box = inner
    return roads


def estuaries(w, h, r):
    roads = set()
    x, y = 0, r.randint(h//3, 2*h//3)
    while x < w-1:
        end = min(w-1, x+r.randint(5, 13))
        end_y = r.randint(h//3, 2*h//3)
        middle = (end+x)//2
        branches = [r.randint(0, max(0, min(y, end_y)-2)),
                    r.randint(min(h-1, max(y, end_y)+2), h-1)]
        if end-x > 6 and r.random() < .55:
            branches.append((y+end_y)//2)
        for branch in branches:
            a, b = (x, y), (middle, branch)
            c, d = (min(end, middle+r.randint(0, 2)), branch), (end, end_y)
            line(roads, a, b)
            line(roads, b, c)
            line(roads, c, d)
        x, y = end, end_y
    return roads


def patches(w, h, r, island):
    roads, centers = set(), {}
    cols, rows = max(2, w//r.randint(6, 9)), max(2, h//r.randint(6, 10))
    for j in range(rows):
        for i in range(cols):
            x0, x1 = i*w//cols, (i+1)*w//cols-1
            y0, y1 = j*h//rows, (j+1)*h//rows-1
            x, y = (x0+x1)//2+r.randint(0, 1), (y0+y1)//2+r.randint(0, 1)
            centers[i, j] = x, y
            if island:
                blob(roads, (x, y), r.randint(1, max(1, (x1-x0)//2-1)),
                     r.randint(1, max(1, (y1-y0)//2-1)))
            else:
                left, top = x0+r.randint(0, 1), y0+r.randint(0, 1)
                right, bottom = x1-r.randint(1, 2), y1-r.randint(1, 2)
                for yy in range(top, max(bottom, y)+1):
                    inset = int(yy == top or yy == bottom) * r.randint(0, 1)
                    line(roads, (min(x, left+inset), yy), (max(x, right-inset), yy))
    # Random spanning tree on neighboring regions, plus a few extra doors/bridges.
    edges = [((i, j), (i+di, j+dj)) for i, j in centers for di, dj in ((1, 0), (0, 1))
             if (i+di, j+dj) in centers]
    r.shuffle(edges)
    parent = {p: p for p in centers}
    def root(p):
        while p != parent[p]:
            p = parent[p]
        return p
    for a, b in edges:
        ra, rb = root(a), root(b)
        if ra != rb or r.random() < (.15 if island else .3):
            parent[ra] = rb
            elbow(roads, centers[a], centers[b], r)
    return roads


def branching(w, h, r, maze):
    nodes = [(x, y) for y in range(0, h, 2) for x in range(0, w, 2)]
    initial = r.choice(nodes)
    active, visited, roads = [initial], {initial}, {initial}
    while active:
        index = -1 if maze and r.random() < .96 else r.randrange(len(active))
        x, y = active[index]
        choices = [(x+2*dx, y+2*dy) for dx, dy in CARDINAL
                   if 0 <= x+2*dx < w and 0 <= y+2*dy < h
                   and (x+2*dx, y+2*dy) not in visited]
        if not choices:
            active.pop(index)
            continue
        nxt = r.choice(choices)
        line(roads, (x, y), nxt)
        visited.add(nxt)
        active.append(nxt)
    if maze and r.random() < .62:
        links = [(x, y) for x in range(1, w-1) for y in range(1, h-1)
                 if (x+y)%2 and (x, y) not in roads]
        roads.update(r.sample(links, min(len(links), r.randint(1, 8))))
    return roads


def terraces(w, h, r):
    roads = set()
    y = 0
    left, right = r.randint(0, 2), w-1-r.randint(0, 2)
    side = r.randrange(2)
    while True:
        line(roads, (left, y), (right, y))
        z = y + r.randint(2, 5)
        if z >= h:
            break
        nl, nr = r.randint(0, max(1, w//5)), w-1-r.randint(0, max(1, w//5))
        x = right if side else left
        nx = nr if side else nl
        line(roads, (x, y), (x, z))
        line(roads, (x, z), (nx, z))
        if z-y >= 3 and r.random() < .7:
            spur = r.randint(left+1, right-1)
            line(roads, (spur, y), (spur, z-2))
        left, right, y, side = nl, nr, z, 1-side
    return roads


def caverns(w, h, r):
    roads = set()
    points = [(r.randrange(w), r.randrange(h)) for _ in range(r.randint(10, 25))]
    for i, point in enumerate(points):
        blob(roads, point, r.randint(1, max(2, w//6)), r.randint(1, max(2, h//5)))
        if i:
            nearest = min(points[:i], key=lambda q: abs(q[0]-point[0])+abs(q[1]-point[1]))
            line(roads, point, nearest)
    for _ in range(r.randint(1, 8)):
        x, y = r.randint(2, w-3), r.randint(2, h-3)
        if all((x+i, y+j) in roads for i in (-1, 0, 1) for j in (-1, 0, 1)):
            roads.remove((x, y))
    return roads


def hubs(w, h, r):
    roads = set()
    centers = [(r.randint(w//3, 2*w//3), r.randint(h//3, 2*h//3))]
    if r.random() < .55:
        centers.append((r.randint(2, w-3), r.randint(2, h-3)))
        line(roads, *centers)
    count, phase = r.randint(5, 11), r.random()*2*math.pi
    for i in range(count):
        angle = phase+2*math.pi*(i+r.uniform(-.18, .18))/count
        c, s = math.cos(angle), math.sin(angle)
        scale = .48/max(abs(c), abs(s))
        tip = (round((.5+scale*c)*(w-1)), round((.5+scale*s)*(h-1)))
        center = min(centers, key=lambda p: (p[0]-tip[0])**2+(p[1]-tip[1])**2)
        line(roads, center, tip)
        if r.random() < .33:
            blob(roads, tip, 1, r.randint(1, 2))
    for p in centers:
        blob(roads, p, r.randint(1, 3), r.randint(1, 3))
    return roads


def baffles(w, h, r):
    roads = {(x, y) for x in range(w) for y in range(h)}
    x = r.randint(2, 4)
    while x < w-1:
        gates = set()
        for _ in range(r.choice((1, 1, 2, 3))):
            a = r.randrange(h)
            gates.update(range(a, a+r.randint(1, 3)))
        roads.difference_update((x, y) for y in range(h) if y not in gates)
        x += r.randint(3, 7)
    return roads


BUILDERS = {"rings": rings, "estuaries": estuaries, "chambers": lambda w,h,r: patches(w,h,r,False),
            "trees": lambda w,h,r: branching(w,h,r,False), "terraces": terraces,
            "mazes": lambda w,h,r: branching(w,h,r,True), "islands": lambda w,h,r: patches(w,h,r,True),
            "caverns": caverns, "hubs": hubs, "baffles": baffles}


def graph(roads):
    return {p: [(x+dx, y+dy) for dx, dy in DIRECTIONS if (x+dx, y+dy) in roads
                and (not dx or not dy or ((x+dx, y) in roads and (x, y+dy) in roads))]
            for p in roads for x, y in (p,)}


def distances(adj, start):
    pred, dist = {start: None}, {start: 0}
    queue = deque([start])
    while queue:
        p = queue.popleft()
        for q in adj[p]:
            if q not in dist:
                dist[q], pred[q] = dist[p]+1, p
                queue.append(q)
    return dist, pred


def route(pred, target):
    result = [target]
    while pred[result[-1]] is not None:
        result.append(pred[result[-1]])
    return result[::-1]


def rows_from(w, h, roads, labels):
    return ["".join(labels.get((x, y), "." if (x, y) in roads else "#") for x in range(w))
            for y in range(h)]


def wall_hash(roads):
    xmin = min(x for x, y in roads)
    ymin = min(y for x, y in roads)
    w, h = max(x for x, y in roads)-xmin+1, max(y for x, y in roads)-ymin+1
    rows = rows_from(w, h, {(x-xmin, y-ymin) for x, y in roads}, {})
    options = []
    for _ in range(4):
        options.extend(("\n".join(rows), "\n".join(row[::-1] for row in rows)))
        rows = ["".join(chars) for chars in zip(*rows[::-1])]
    return hashlib.sha256(min(options).encode()).hexdigest()


class Retry(Exception):
    pass


def build(family, nf, nr, rng, seen):
    w, h = rng.randint(14, 48), rng.randint(11, 34)
    roads = {(x,y) for x,y in BUILDERS[family](w,h,rng) if 0 <= x < w and 0 <= y < h}
    if rng.random() < .5:
        w, h = h, w
        roads = {(y,x) for x,y in roads}
    if rng.random() < .5:
        roads = {(w-1-x,y) for x,y in roads}
    if rng.random() < .5:
        roads = {(x,h-1-y) for x,y in roads}
    # Some layouts have complete boundary walls, others expose road cells at the edge.
    if rng.random() < .23:
        roads = {(x+1,y+1) for x,y in roads}
        w, h = w+2, h+2
    if len(roads) <= nf+nr+3:
        raise Retry("too few road cells")
    adj = graph(roads)
    first = rng.choice(sorted(roads))
    firstdist, _ = distances(adj, first)
    if len(firstdist) != len(roads):
        raise Retry("disconnected by clipping")
    candidates = sorted(firstdist, key=lambda p:(firstdist[p],p))
    start = rng.choice(candidates[len(candidates)//2:] if rng.random()<.77 else candidates)
    dist, pred = distances(adj, start)
    candidates = sorted(dist, key=lambda p: (dist[p], p))
    goal = rng.choice(candidates[int(len(candidates)*rng.uniform(.62,.95)):])
    direct = route(pred, goal)
    d = len(direct)-1
    if d < 10:
        raise Retry("short route")
    needed = [sym for sym,count in (("F",nf),("R",nr)) if count and rng.random()<.63]
    rng.shuffle(needed)
    labels = {start:"A",goal:"B"}
    waypoints = []
    for k, sym in enumerate(needed):
        # Stations on or beside different portions of the shortest route, with jitter.
        frac = rng.uniform(.14,.66) if len(needed)==1 else rng.uniform(.12,.35)+k*.32
        origin = direct[max(1,min(d-1, round(d*frac)))]
        pos = origin
        if rng.random() < .66:
            for _ in range(rng.randint(1,5)):
                pos = rng.choice(adj[pos])
        if pos in labels:
            pos = origin
        if pos in labels:
            raise Retry("service placement conflict")
        labels[pos] = sym
        waypoints.append(pos)
    path = [start]
    for target in [*waypoints, goal]:
        _, subpred = distances(adj, path[-1])
        path.extend(route(subpred,target)[1:])
    if goal in path[:-1]:
        raise Retry("witness passes goal early")
    slots = sorted(roads-labels.keys())
    rng.shuffle(slots)
    for sym, count in (("F",nf),("R",nr)):
        for _ in range(count - list(labels.values()).count(sym)):
            labels[slots.pop()] = sym
    fuel, health = [], []
    for sym, step, output in (("F",1,fuel),("R",2,health)):
        arrivals = [i for i,p in enumerate(path[1:],1) if labels.get(p)==sym]
        first_event = arrivals[0] if arrivals else len(path)-1
        # Before first service a stock of s survives every tick strictly before step*s.
        # Position SUCCESS and arrival service both take priority over depletion.
        lower = (first_event+step-1)//step
        if sym in needed:
            upper = min(100,(d-1)//step)
        else:
            lower = max(lower,(len(path)-1+step-1)//step)
            upper = min(100,lower+rng.choice((4,12,30,85)))
        if lower > upper:
            raise Retry("initial stock cannot realize intended class")
        output.append(rng.randint(lower,upper))
        if any(b-a>100*step-1 for a,b in zip(arrivals,[*arrivals[1:],len(path)-1])):
            raise Retry("stock between services unverified")
    fingerprint = wall_hash(roads)
    if fingerprint in seen:
        raise Retry("duplicate canonical walls")
    return (dict(grid=rows_from(w,h,roads,labels),fuel=fuel[0],health=health[0]),
            path, d, fingerprint, sorted(needed))


def dump(path, values):
    with path.open("w",encoding="utf-8",newline="\n") as f:
        for value in values:
            f.write(json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--diplom",type=Path,default=Path("C:/Users/David/University/Diplom"))
    parser.add_argument("--seed",type=int,default=180012)
    parser.add_argument("--train-per-family",type=int,default=50)
    parser.add_argument("--dev-per-family",type=int,default=10)
    args = parser.parse_args()
    sys.path.insert(0,str(args.diplom.resolve()))
    from maze.levels import Level
    from maze.environment import Environment, Status
    from maze.interface import Move
    args.out.mkdir(parents=True,exist_ok=True)
    seen = set()
    measurements, errors = [], Counter()
    for split, count in (("train",args.train_per_family),("dev",args.dev_per_family)):
        maps = []
        for fi, family in enumerate(FAMILIES):
            for i in range(count):
                # Balance station counts in blocks of ten per family; all 100 combinations per block across families.
                nf = (i+3*fi+i//10)%10
                # Difference nr-3*nf must permute all 10 families.
                nr = (3*nf+fi+3*(i//10)+(1 if split=="dev" else 0))%10
                seed = int.from_bytes(hashlib.sha256(f"{args.seed}/{split}/{family}/{i}".encode()).digest()[:8],"big")
                rng = random.Random(seed)
                for attempt in range(1000):
                    try:
                        data, path, length, fingerprint, needed = build(family,nf,nr,rng,seen)
                        break
                    except Retry as exc:
                        errors[str(exc)] += 1
                else:
                    raise RuntimeError(f"No candidate for {split}/{family}/{i}")
                name = f"e18-{split}-{family}-{i+1:03}"
                row = dict(name=name,family=family,**data)
                level = Level.parse("\n".join([name,f"{data['fuel']} {data['health']}",*data["grid"]]))
                env = Environment(level)
                for a,b in zip(path,path[1:]):
                    env.step(Move((b[0]-a[0],b[1]-a[1])))
                    if not env.moved or env.position!=b:
                        raise RuntimeError(f"Native dynamics rejected a witness move on {name}")
                if env.status != Status.SUCCESS:
                    raise RuntimeError(f"Native dynamics rejected {name}: {env.status}")
                seen.add(fingerprint)
                maps.append(row)
                measurements.append(dict(name=name,split=split,family=family,seed=seed,
                    rejected_candidates=attempt,walls=fingerprint,shortest=length,moves=env.steps,
                    width=len(level.grid[0]),height=len(level.grid),fuel_stations=nf,repair_stations=nr,
                    fuel=level.fuel,health=level.health,refuels=env.refuels,repairs=env.repairs,
                    necessarily_used=needed,status=env.status.name,
                    boundary_road=any(row[0]!="#" or row[-1]!="#" for row in level.grid)
                    or any(ch!="#" for ch in level.grid[0]+level.grid[-1])))
        random.Random(f"{args.seed}/{split}/order").shuffle(maps)
        dump(args.out/f"{split}.jsonl",maps)
    dump(args.out/"measurements.jsonl",measurements)
    output = dict(seed=args.seed,python=sys.version,unique_geometries=len(seen),rejections=dict(errors),splits={})
    for split in ("train","dev"):
        members = [x for x in measurements if x["split"]==split]
        output["splits"][split] = dict(total=len(members),
            families=dict(Counter(x["family"] for x in members)),
            service_required=dict(Counter("".join(x["necessarily_used"]) or "none" for x in members)),
            station_pairs=len({(x["fuel_stations"],x["repair_stations"]) for x in members}),
            exposed_boundary=sum(x["boundary_road"] for x in members),
            sha256=hashlib.sha256((args.out/f"{split}.jsonl").read_bytes()).hexdigest())
    (args.out/"summary.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
