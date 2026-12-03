"""V82-AUDIT-1. Compare simulated options with a separate walk on small grids."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE.parent),str(ROOT/"results/E-0018"),str(ROOT)]
import policy_impl as actual
from maze.grid import cell, destination, wave

MOVES=actual.MOVES
CLOCKWISE=(0,4,1,5,2,6,3,7)


@dataclass
class State:
    pos: tuple
    fuel: int
    health: int
    phase: int
    prev: tuple | None = None
    last: int = -1
    moved: bool = False
    stop: str = ""
    moves: tuple = ()
    bumps: int = 0


def choose(grid, state, intended):
    legal=[]
    for i,move in enumerate(MOVES):
        target=destination(grid,state.pos,move)
        if target is None:
            continue
        arc=(CLOCKWISE.index(i)-CLOCKWISE.index(intended))%8
        legal.append((target==state.prev,min(arc,8-arc),i))
    return min(legal)[2] if legal else intended


def march(grid,start,goal,stocks,commands,compare_local=False):
    s=State(start,*stocks)
    for t,intended in enumerate(commands):
        if s.stop:
            break
        action=intended if t==0 else choose(grid,s,intended)
        if t and compare_local:
            v=view(grid,s,goal,{})
            assert actual.steer(v,intended,s.prev)==action
        new=destination(grid,s.pos,MOVES[action])
        s.fuel-=1
        if s.phase: s.health-=1
        s.phase=1-s.phase
        s.prev=s.pos if new is not None else None
        s.last=action
        s.moved=new is not None
        s.moves+= (action,)
        if new is None:
            s.bumps+=1
        else:
            s.pos=new
            char=cell(grid,*new)
            if char=="F":s.fuel=100
            if char=="R":s.health=100
        if s.pos==goal:
            s.stop="B"
        elif min(s.fuel,s.health)<=0:
            s.stop="depleted"
    return s


def view(grid,s,goal,fields):
    x,y=s.pos
    window=tuple("".join(cell(grid,x+dx,y+dy) for dx in (-1,0,1)) for dy in (-1,0,1))
    def nearest(kind):
        return min((field[s.pos] for (_,char),field in fields.items() if char==kind and s.pos in field),default=None)
    return actual.BlindView(memory=tuple("?"*len(row) for row in grid),window=window,position=s.pos,
                            dx=goal[0]-x,dy=goal[1]-y,fuel_distance=nearest("F"),repair_distance=nearest("R"),
                            last_move=None if s.last<0 else MOVES[s.last],moved=s.moved)


def boundary(s,goal,fields):
    if s.stop:return 2.0 if s.stop=="B" else -20.0
    sites=[site for site in fields if site[1]!="B"]
    routes=[()] + [(i,) for i in sites] + [(i,j) for i in sites for j in sites if i[1]!=j[1]]
    values=[]
    for route in routes:
        fuel=s.fuel
        life=2*s.health-s.phase
        phase=s.phase
        pos=s.pos
        total=deficit=0
        for target in (*route,(goal,"B")):
            d=fields[target].get(pos)
            if d is None:break
            if d==0 and target[1]!="B":continue
            deficit=max(deficit,d+int(target[1]=="R")-fuel,d+int(target[1]=="F")-life)
            total+=d
            phase=(phase+d)%2
            fuel=100 if target[1]=="F" else fuel-d
            life=200-phase if target[1]=="R" else life-d
            pos=target[0]
        else:
            values.append(-min(100,total)/20-.2*min(40,deficit))
    return max(values) if values else -10-.02*max(abs(s.pos[0]-goal[0]),abs(s.pos[1]-goal[1]))


def audit(grids,start,goal):
    width=len(grids[0][0])
    index=lambda p:p[1]*width+p[0]
    stocks=[(70,45,0),(1,30,0),(30,1,1),(3,2,1)]
    boards=np.asarray([[[int(c!="#") for c in row] for row in g] for g in grids],dtype=np.uint8)
    kinds=np.asarray([[{"F":1,"R":2}.get(c,0) for c in row] for row in grids[0]],dtype=np.uint8)
    report={}
    for pre,post in ((1,1),(3,5)):
        u,keys,paths=actual.table(boards,kinds,index(start),index(goal),stocks,pre,post)
        maximum=0
        counts={"tails":0,"terminal_B":0,"terminal_depleted":0,"keys":0,"max_commands":0}
        for k,g in enumerate(grids):
            sites=[((x,y),c) for y,row in enumerate(g) for x,c in enumerate(row) if c in "FR"]+[(goal,"B")]
            fields={site:{p:d for p,d,_ in wave(g,[site[0]])} for site in sites}
            for a in range(8):
                shadow=march(g,start,goal,(100,100,0),[a]*pre)
                expected_key=actual.public_key(view(g,shadow,goal,fields))
                assert tuple(keys[k,a])==expected_key
                counts["keys"]+=1
                for j,res in enumerate(stocks):
                    for b in range(8):
                        s=march(g,start,goal,res,[a]*pre+[b]*post,compare_local=(j==0))
                        code=sum((move+1)<<(4*t) for t,move in enumerate(s.moves))
                        assert int(paths[k,j,a,b])==code
                        expected=boundary(s,goal,fields)-.01*len(s.moves)-.25*s.bumps
                        error=abs(float(u[k,j,a,b])-expected)
                        assert error<3e-6,(k,j,a,b,s,expected,u[k,j,a,b])
                        maximum=max(maximum,error)
                        counts["tails"]+=1
                        if s.stop:counts["terminal_"+s.stop]+=1
                        counts["max_commands"]=max(counts["max_commands"],len(s.moves))
        report[f"{pre}+{post}"]=dict(counts, max_absolute_error=maximum)
    return report


if __name__=="__main__":
    grids=[("#########","####...##","#.......#","##....###","#########"),
           ("#########","######.##","#.......#","##.######","#########")]
    assert all(r[0:3]==s[0:3] for r,s in zip(*grids,strict=True))
    out=dict(aliased_initial_window=audit(grids,(1,2),(7,2)),
             service_corridor=audit([("########","#.FR...#","########")],(1,1),(6,1)),
             isolated=audit([("#####","#.#.#","#####")],(1,1),(3,1)))
    out["sources"]={p:sha256((HERE.parent/p).read_bytes()).hexdigest() for p in
                    ("options.cpp","options.dll","world.hpp","policy_impl.py")}
    with (HERE/"V82-AUDIT-1-native.json").open("x",encoding="utf-8") as file:
        json.dump(out,file,indent=2)
    print(json.dumps(out))
