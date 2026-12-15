"""Контрфактическая скрытая геометрия только для учебной карты, проверка полной поездкой."""
from collections import deque
from itertools import chain, combinations, islice
import json

from audit import DIPLOM, HERE, TRAIN, DIRS, Replay, check, geom, save, sha
from early_bound import first_action_info


def reflected(row,xy,radius,mode):
    x,y = xy
    old = row["grid"]
    out = [list(s) for s in old]
    for yy in range(y-radius,y+radius+1):
        for xx in range(x-radius,x+radius+1):
            dx,dy = xx-x,yy-y
            if mode & 4:
                dx,dy = dy,dx
            if mode & 1:
                dx = -dx
            if mode & 2:
                dy = -dy
            # Coordinates outside the frame are fixed walls.
            inside = 0 < xx < len(old[0])-1 and 0 < yy < len(old)-1
            sx,sy = x+dx,y+dy
            c = old[sy][sx] if 0 < sx < len(old[0])-1 and 0 < sy < len(old)-1 else "#"
            if not inside:
                if c != "#":
                    return None
                continue
            if old[yy][xx] != c and (old[yy][xx] in "ABFR" or c in "ABFR" or max(abs(xx-x),abs(yy-y)) < 2):
                return None
            out[yy][xx] = c
    grid = ["".join(s) for s in out]
    return {**row,"grid":grid,"geometry":geom(grid)} if grid != old else None


def sensor_distances(roads, width, start, targets, bounds):
    # The fixed border is entirely walls, so horizontal shifts cannot join adjacent rows.
    seen = start
    dist = [None,None]
    masks = []
    for dx,dy in ((1,1),(-1,1),(1,-1),(-1,-1)):
        horizontal = roads << 1 if dx==1 else roads >> 1
        vertical = roads << width if dy==1 else roads >> width
        masks.append((dx+dy*width,horizontal&vertical))
    for step in range(1,max(bounds)+1):
        nxt = seen<<1 | seen>>1 | seen<<width | seen>>width
        for offset,mask in masks:
            nxt |= (seen<<offset if offset>0 else seen>>-offset) & mask
        seen |= nxt&roads
        for i,target in enumerate(targets):
            if dist[i] is None and seen&target:
                dist[i] = step
                if step != bounds[i]:
                    return False
            if dist[i] is None and step >= bounds[i]:
                return False
    return dist == bounds


def rewire(row,r,good,limit=15000):
    x,y = r.xy
    w = r.w
    base = sum(1<<(yy*w+xx) for yy,s in enumerate(r.grid) for xx,c in enumerate(s) if c!="#")
    start = 1<<(y*w+x)
    targets = [sum(1<<(yy*w+xx) for xx,yy in r.find(s)) for s in "FR"]
    bounds = [r.distances[s][r.xy] for s in "FR"]
    check(sensor_distances(base,w,start,targets,bounds), "битовые расстояния исходной карты")
    q = r.target(x,y,*DIRS[good])
    cuts = [(xx,yy) for yy in range(q[1]-1,q[1]+2) for xx in range(q[0]-1,q[0]+2)
            if 0<xx<w-1 and 0<yy<r.h-1 and max(abs(xx-x),abs(yy-y))>=2 and r.grid[yy][xx]=="."]
    if not cuts:
        return
    new = base
    for xx,yy in cuts:
        new &= ~(1<<(yy*w+xx))
    openings = []
    for yy in range(max(1,y-10), min(r.h-1,y+11)):
        for xx in range(max(1,x-10),min(w-1,x+11)):
            if r.grid[yy][xx]=="#" and max(abs(xx-x),abs(yy-y))>=2:
                openings.append((abs(xx-x)+abs(yy-y),xx,yy))
    openings.sort()
    for sites in islice(chain(((i,) for i in openings),combinations(openings,2)),limit):
        candidate = new
        for _,xx,yy in sites:
            candidate |= 1<<(yy*w+xx)
        if not sensor_distances(candidate,w,start,targets,bounds):
            continue
        grid = [list(s) for s in r.grid]
        for xx,yy in cuts:
            grid[yy][xx] = "#"
        for _,xx,yy in sites:
            grid[yy][xx] = "."
        yield {**row,"grid":["".join(line) for line in grid]}, dict(cut=cuts,opened=sites)


def win_path(row,first):
    """Construct an actual replayable path along shortest legs to the next F/R/B."""
    r = Replay(row)
    r.advance(first)
    sites = r.find("F")+r.find("R")+[r.goal]
    fields = {p:r.shortest([p]) for p in sites}
    queue = deque([([first], r.xy, r.f,r.hlt)])
    seen = {}
    while queue:
        path, xy, fuel, health = queue.popleft()
        if xy == r.goal:
            replay = Replay(row)
            for a in path:
                replay.advance(a)
            check(replay.status == "SUCCESS", row["name"])
            return path
        state = xy,len(path)%2
        previous = seen.setdefault(state,[])
        if any(f>=fuel and h>=health for f,h in previous):
            continue
        previous.append((fuel,health))
        for target in sites:
            dist = fields[target]
            pos,f,h = xy,fuel,health
            actions = []
            while pos != target and min(f,h)>0:
                d = dist.get(pos)
                if d is None:
                    break
                for a,delta in enumerate(DIRS):
                    nxt = r.target(*pos,*delta)
                    if nxt is not None and dist.get(nxt) == d-1:
                        break
                actions.append(a)
                pos = nxt
                f -= 1
                h -= int((len(path)+len(actions))%2 == 0)
                c = r.grid[pos[1]][pos[0]]
                if c == "F":
                    f = 100
                elif c == "R":
                    h = 100
                if pos == r.goal:
                    break
            if actions and (pos == r.goal or min(f,h)>0) and (pos == target or pos == r.goal):
                queue.append((path+actions,pos,f,h))
    return None


def main():
    raw = (DIPLOM/TRAIN[0]).read_bytes()
    check(sha(raw.replace(b"\r\n",b"\n")) == TRAIN[1], "train digest")
    rows = {r["name"]:r for r in map(json.loads,raw.splitlines())}
    examples = json.loads((HERE/"early-bound.json").read_bytes())["examples"]
    attempts = 0
    for item in examples:
        if len(item["first_actions"]) != 1:
            continue
        row = rows[item["name"]]
        key,may,_,r = first_action_info(row)
        def variants():
            for radius in range(2,8):
                for mode in range(1,8):
                    yield reflected(row,r.xy,radius,mode), dict(radius=radius,transform=mode)
            yield from rewire(row,r,may[0])
        for twin,perturbation in variants():
            if twin is None:
                continue
            attempts += 1
            try:
                obs,pref,_,_ = first_action_info(twin)
            except KeyError:  # A disconnected F, R or B fails the fixed-sensor condition.
                continue
            if obs != key or not pref or set(may)&set(pref):
                continue
            original_path = win_path(row,may[0])
            new_path = next((path for a in pref if (path:=win_path(twin,a))),None)
            if not (original_path and new_path):
                continue
            result = dict(source=row["name"],train_sha256=TRAIN[1],observation_sha256=key,perturbation=perturbation,
                tested_variants=attempts,original_geometry=geom(row["grid"]),counterfactual_geometry=geom(twin["grid"]),
                fuel=r.f,health=r.hlt,grid_original=row["grid"],grid_counterfactual=twin["grid"],
                necessary_original=may,necessary_counterfactual=pref,
                successful_original=original_path,successful_counterfactual=new_path)
            save(HERE/"pair-witness.json",result)
            print(row["name"],may,pref,len(original_path),len(new_path),attempts)
            return
    print(f"No disjoint successful twin in {attempts} fixed transforms.")


if __name__ == "__main__":
    main()
