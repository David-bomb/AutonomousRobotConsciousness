"""Reachability bounds from known walls and the currently displayed remaining fuel."""
from collections import deque
from functools import lru_cache
from maze.interface import Move

MOVES=tuple(Move)


@lru_cache(2048)
def goal_distance(memory,start,goal,optimistic):
    w=len(memory[0]);h=len(memory);queue=deque([(start,0)]);seen={start}
    def open_cell(x,y):
        if not (0<x<w-1 and 0<y<h-1):return False
        c=memory[y][x]
        return c!="#" and (optimistic or c!="?" or (x,y)==goal)
    while queue:
        (x,y),d=queue.popleft()
        if (x,y)==goal:return d
        for move in MOVES:
            dx,dy=move.value;a,b=x+dx,y+dy
            if (a,b) in seen or not open_cell(a,b):continue
            if dx and dy and not (open_cell(a,y) and open_cell(x,b)):continue
            seen.add((a,b));queue.append(((a,b),d+1))
    return 10000


@lru_cache(4096)
def gate(v,slack,proof):
    if not v.fuel_distance or not 0<=v.fuel-v.fuel_distance<=slack:return False
    if max(abs(v.dx),abs(v.dy))>v.fuel:return True
    x,y=v.position
    return goal_distance(v.memory,(x,y),(x+v.dx,y+v.dy),proof)>v.fuel
