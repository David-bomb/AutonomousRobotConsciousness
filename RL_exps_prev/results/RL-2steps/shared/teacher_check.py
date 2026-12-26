"""Verify every legal first action against a cell-wise breadth-first search."""
from collections import deque
from importlib import import_module
from types import SimpleNamespace
from maze.levels import Level
from maze.grid import destination
from maze.interface import Move
teacher_mod = import_module("results.RL-2steps.shared.teacher")
Teacher, INF = teacher_mod.Teacher, teacher_mod.INF
MOVES = tuple(Move)

def brute(level, p, f, h, s, cap):
    work = deque([(p, f, h, s, 0)])
    seen = set()
    while work:
        p,f,h,s,n = work.popleft()
        if p == level.goal:
            return n
        if min(f,h) <= 0 or n == cap:
            continue
        key = p,f,h,s%2
        if key in seen:
            continue
        seen.add(key)
        for m in MOVES:
            q = destination(level.grid,p,m)
            if q is None:
                continue
            tile = level.grid[q[1]][q[0]]
            nf = 100 if tile == "F" else f-1
            # The loss is charged on actions 2,4,... of the episode.
            nh = 100 if tile == "R" else h-int((s+1)%2==0)
            work.append((q,nf,nh,s+1,n+1))
    return INF

def test():
    levels=[Level.parse("one\n5 3\n########\n#A.F.RB#\n########"),
            Level.parse("two\n5 3\n########\n#A...RB#\n#.#F...#\n########")]
    n=0
    for level in levels:
        t=Teacher(level)
        for p in t.edges:
            for s in (0,1):
                for fuel,h in ((1,1),(1,2),(2,1),(3,1),(3,2),(7,7)):
                    expected=brute(level,p,fuel,h,s,15)
                    actual=t.remaining(p,fuel,h,s)
                    assert (expected if expected!=INF else INF)==(actual if actual<=15 else INF),(p,fuel,h,s,expected,actual)
                    n+=1
    return n

if __name__=="__main__":
    print("Compared states",test())