"""Independent static teacher audit of AM01, from stored T01 witness tapes."""
from collections import Counter, deque
from audit_archive import HERE, ROOT, RUN, read, rows, write

OFFSETS = ((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def legal(grid, current):
    x,y = current
    for a,(dx,dy) in enumerate(OFFSETS):
        xx,yy = x+dx,y+dy
        if not (0<=xx<len(grid[0]) and 0<=yy<len(grid)):
            continue
        if "#" in (grid[yy][xx],grid[y][xx],grid[yy][x]):
            continue
        yield a,(xx,yy)


def distances(grid,target):
    d = {target:0}
    queue = deque([target])
    while queue:
        p = queue.popleft()
        for _,n in legal(grid,p):
            if n not in d:
                d[n] = d[p]+1
                queue.append(n)
    return d


def main():
    raw = rows(RUN/"AM01p/snapshots.jsonl") + rows(RUN/"AM01t/snapshots.jsonl")
    snaps = {(r["name"],r["step"]):r for r in raw}
    all_names = {r["name"] for r in raw}
    maps = {r["name"]:r for r in rows(ROOT/"results/E-0020/train-t01/train.jsonl") if r["name"] in all_names}
    labels = {r["name"]:r for r in rows(ROOT/"results/E-0041/runs/Y01L/labels.jsonl") if r["name"] in all_names}
    counters = Counter()
    for name,row in maps.items():
        grid = row["grid"]
        label = labels[name]
        path = [tuple(p) for p in label["path"]]
        goal = path[-1]
        assert grid[goal[1]][goal[0]] == "B"
        services = list(zip(label["kinds"],map(tuple,label["sites"])))
        visited,fields = set(),{}
        for step,pos in enumerate(path[:-1]):
            if step>0:
                symbol = grid[pos[1]][pos[0]]
                if symbol in "FR":
                    visited.add(symbol)
            s = snaps.get((name,step))
            if s is None:
                continue
            target = next((p for kind,p in services if kind not in visited),goal)
            if target not in fields:
                fields[target] = distances(grid,target)
            d = fields[target]
            shortest = [a for a,n in legal(grid,pos) if d[n] == d[pos]-1]
            assert shortest == s["true_moves"], (name,step,target,shortest,s["true_moves"])
            counters[s["group"]] += 1
    assert sum(counters.values())==len(raw)==1200
    write("AM01-teacher.json",dict(maps=len(maps),snapshots=counters,identical_all_shortest=1200))

if __name__=="__main__":
    main()
