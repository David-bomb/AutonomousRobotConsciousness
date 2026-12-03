"""Exhaustive finite-horizon reference using native Environment.step, without Pareto pruning."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BRANCH=HERE.parent
ROOT=BRANCH.parents[1]
sys.path[:0]=[str(BRANCH),str(ROOT)]
from maze.environment import Environment, Status
from maze.interface import Move
from maze.levels import Level
from oracle52 import Oracle


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def example(source,limit):
    level=Level.parse("synthetic\n100 100\n"+"\n".join(source))
    env=Environment(level,limit)
    graph=Oracle(level.grid,level.goal)
    counts=Counter()

    @lru_cache(maxsize=None)
    def transitions(p,f,h,t):
        result=[]
        for move in Move:
            env.position=p
            env.fuel,env.health,env.steps=f,h,t
            env.status=Status.RUNNING
            env.refuels=env.repairs=0
            env.step(move)
            counts[env.status.name]+=1
            result.append((env.position,env.fuel,env.health,env.steps,env.status))
        return result

    @lru_cache(maxsize=None)
    def answers(p,f,h,t):
        out=[]
        for x,ff,hh,tt,status in transitions(p,f,h,t):
            if status is Status.SUCCESS:
                v=1
            elif status is Status.RUNNING:
                tail=min((x for x in answers(x,ff,hh,tt) if x>0),default=-1)
                v=tail+1 if tail>0 else -1
            else:
                v=-1
            out.append(v)
        return tuple(out)

    positions=[(x,y) for y,row in enumerate(level.grid) for x,ch in enumerate(row) if ch not in "#B"]
    roots=0
    with_mix=0
    for p in positions:
        for f in (1,2,4,100):
            for h in (1,2,4,100):
                for t in range(limit):
                    expected=answers(p,f,h,t)
                    actual=graph.options(p,f,h,t,limit)
                    if expected!=actual:
                        raise AssertionError(dict(grid=source,state=(p,f,h,t),expected=expected,actual=actual))
                    roots+=1
                    with_mix+=min(actual)<0<max(actual)
    return dict(grid=source,limit=limit,root_states=roots,exact_options=8*roots,
                mixed_live_dead=with_mix,expanded_full_states=answers.cache_info().currsize,terminal_edges=counts)


def parity_corridor():
    cells=["."]*202
    for x,ch in ((0,"A"),(1,"R"),(70,"F"),(140,"F"),(201,"B")):
        cells[x]=ch
    level=Level.parse("parity\n100 1\n"+"".join(cells))
    oracle=Oracle(level.grid,level.goal)
    ans=oracle.options(level.start,100,1,0,202)
    assert ans[1]==-1 and all(n==202 for i,n in enumerate(ans) if i!=1)
    env=Environment(level,202)
    env.step(Move.NORTH)
    assert not env.moved and not env.repairs and env.health==1
    for _ in range(201):
        env.step(Move.EAST)
    assert (env.status,env.steps,env.health,env.refuels,env.repairs)==(Status.SUCCESS,202,0,2,1)
    return dict(options=ans,status=env.status.name,steps=env.steps,final_health=env.health,refuels=env.refuels,repairs=env.repairs)


def main():
    pins={"teacher52.cpp":"77f6576106b65d10033101c8f4980c3f94a62f6e6db39d4c054a5bf59df570ff",
          "teacher52.dll":"d340b5a82bd8435c7eed6e53c68ef473008b63dc6475d5bac609b7ae1c8edb9c",
          "oracle52.py":"140cbcd74aa8c3cc92b107b59d1b4de739c2b9d16f1f07ce2ab6072799d1dc0a"}
    assert all(digest(BRANCH/f)==h for f,h in pins.items())
    panels=[(("AB",),3),(("A.B",),5),(("AFRB",),6),(("A#.",".RB"),6),
            (("A#R","..F","#.B"),7),(("A#B","###","F.R"),5)]
    small=[example(g,n) for g,n in panels]
    r=dict(scope="constructed grids only",small=small,all_small_roots=sum(i["root_states"] for i in small),
           all_small_options=sum(i["exact_options"] for i in small),differences=[],corridor=parity_corridor(),
           pins=pins,physics={p:digest(ROOT/"maze"/(p+".py")) for p in ("environment","grid","levels","interface")},
           audit_sha256=digest(Path(__file__)))
    with (HERE/"independent-oracle.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(r,f,indent=2)
        f.write("\n")
    print(r["all_small_roots"],r["all_small_options"],r["corridor"])


if __name__=="__main__":
    main()
