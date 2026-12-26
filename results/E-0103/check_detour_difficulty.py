"""Независимо проверить минимальное число удалений от B среди кратчайших путей."""
from collections import Counter
import heapq
from pathlib import Path
import random

from detour_difficulty import OUT, features
from frontier_data import FOLDER
from maze.grid import destination
from maze.interface import Move
from protocol import course, digest, read


def lexicographic(row):
    grid=tuple(row["grid"])
    start=course.locate(grid,"A")
    goal=course.locate(grid,"B")
    def radius(p): return max(abs(p[0]-goal[0]),abs(p[1]-goal[1]))
    best={start:(0,0)}
    queue=[(0,0,start)]
    while queue:
        steps,out,p=heapq.heappop(queue)
        if best[p]!=(steps,out): continue
        if p==goal: return steps,out
        for direction in Move:
            nxt=destination(grid,p,direction)
            if nxt is None: continue
            value=steps+1,out+int(radius(nxt)>radius(p))
            if nxt not in best or value<best[nxt]:
                best[nxt]=value
                heapq.heappush(queue,(*value,nxt))
    raise AssertionError("Training row must have a feasible route")


def main():
    stats=Counter()
    for split in ("train","probe"):
        groups=read(FOLDER/(split+".json"))
        for band,rows in groups.items():
            n=min(40,len(rows))
            for r in random.Random(f"E103-detour-qa/{split}/{band}").sample(rows,n):
                observed=features(r)
                assert lexicographic(r)==(observed["geometric"],observed["uphill"])
                assert observed["geometric"]<=observed["native_shortest"] and observed["uphill"]<=observed["geometric"]
                stats.update(examples=1,positive=int(observed["uphill"]>0),stock_longer=observed["extra_stock"])
    assert stats["positive"]>0
    course.register(OUT/"check.json",dict(code=digest(Path(__file__)),registration=digest(OUT/"registration.json"),counts=stats))
    print("Lexicographic route checks",stats,flush=True)


if __name__=="__main__":
    main()
