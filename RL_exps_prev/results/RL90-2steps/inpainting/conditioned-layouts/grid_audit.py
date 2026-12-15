"""Reconstruct exact distances and connectivity from the recorded character grids."""
from collections import Counter, deque
import json
from common import HERE, FRESH, read, write
from ledger import DXY


def measure(grid, view):
    width = len(grid[0])
    positions = {y*width+x for y,row in enumerate(grid) for x,c in enumerate(row) if c != "#"}
    graph = {}
    for p in positions:
        graph[p] = [p+dx+dy*width for dx,dy in DXY if p+dx in positions and p+dy*width in positions and p+dx+dy*width in positions]

    def distances(sources):
        values = dict.fromkeys(sources,0)
        queue = deque(values)
        while queue:
            p = queue.popleft()
            for q in graph[p]:
                if q not in values:
                    values[q] = values[p]+1
                    queue.append(q)
        return values

    x,y = view[2]
    p = y*width+x
    dx,dy = DXY[view[9]] if view[10] else (0,0)
    previous = p-dx-dy*width
    assert grid[y+view[4]][x+view[3]] == "B"
    assert all(c == "?" or c == grid[i][j] for i,row in enumerate(view[0]) for j,c in enumerate(row))
    flat = "".join(grid)
    assert flat.count("B") == 1 and flat.count("F") == flat.count("R") == 2
    gauges = []
    for kind in "FR":
        values = distances(q for q in positions if flat[q] == kind)
        gauges.append([values.get(p,16000),values.get(previous,16000)])
    return gauges, sorted(positions-set(distances([p])))


def main():
    truth = {r["geometry"]:r["grid"] for file in FRESH.glob("valid-*.jsonl") for r in map(json.loads,file.read_bytes().splitlines())}
    counts = Counter()
    exceptions = []
    for path in sorted((HERE/"validation").glob("*.json")):
        row = read(path)
        original = [s.replace("A",".") for s in truth[row["geometry"]]]
        counts["maps"] += 1
        for state in row["states"]:
            v,old = state["view"],state["previous"]
            actual,missing = measure(original,v)
            assert not missing and [g[0] for g in actual] == v[5:7]
            assert all(d is None or actual[j][1] == d for j,d in enumerate(old))
            counts["states"] += 1
            for family,model in state["models"].items():
                for slot,sample in enumerate(model["samples"]):
                    if sample is None:
                        continue
                    gauges, missing = measure(sample["grid"], v)
                    assert gauges == sample["gauges"] and len(missing) == sample.get("unreachable_open",0)
                    category = family+("/proposed" if slot < 2 else "/exact")
                    if slot >= 2:
                        assert [g[0] for g in gauges] == v[5:7]
                        assert all(d is None or gauges[j][1] == d for j,d in enumerate(old))
                    counts[category] += 1
                    if missing:
                        exceptions.append(dict(name=row["name"],geometry=row["geometry"],step=state["step"],mode=family,slot=slot,
                                               unreachable_xy=[[p%len(original[0]),p//len(original[0])] for p in missing]))
    assert len(truth) == counts["maps"] == 800
    write(HERE/"grid-audit.json",dict(counts=counts,disconnected=exceptions))
    print("independent geometry checks",dict(counts),"disconnected samples",len(exceptions),flush=True)


if __name__ == "__main__":
    main()
