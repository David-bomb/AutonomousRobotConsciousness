"""D-MATH and D-REPLAY. The only file-backed navigation bank is the approved T01 train."""
import argparse
from collections import Counter,deque
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from oracle52 import Oracle

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from maze.environment import Environment,Status
from maze.grid import destination
from maze.interface import Move
from maze.levels import Level

MOVES=tuple(Move)
TRAIN=ROOT/"results/E-0020/train-t01/train.jsonl"
SPLIT=ROOT/"results/E-0047/runs/J01/split.json"
PATHS=ROOT/"results/E-0041/runs/Y01L/labels.jsonl"
PINS={TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      SPLIT:"3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a",
      PATHS:"87501d22495b31f995a2e8dff2998bbe3e97a529563d865786826dffe44b8b69"}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,r):
    path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path,r):
    with path.open("a",encoding="utf-8") as file:file.write(json.dumps(r,ensure_ascii=False)+"\n")


def read_lines(path):return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def reference(grid,goal,p,fuel,health,steps,limit):
    links={(x,y):[destination(grid,(x,y),a) for a in MOVES]
           for y,line in enumerate(grid) for x,ch in enumerate(line) if ch!="#"}
    def tick(pos,f,h,t,a):
        ahead=links[pos][a];next_t=t+1
        f-=1;h-=next_t%2==0
        if ahead is not None:
            pos=ahead
            x,y=pos
            if grid[y][x]=="F":f=100
            if grid[y][x]=="R":h=100
        return pos,f,h,next_t
    cache={}
    def after(first):
        if first in cache:return cache[first]
        queue=deque([first]);seen=set()
        while queue:
            u,f,h,t=queue.popleft()
            if u==goal and t<=limit:return t-steps
            if t>=limit or f<=0 or h<=0:continue
            # Identical complete state reached later with the same parity has less time available.
            key=(u,f,h,t%2)
            if key in seen:continue
            seen.add(key)
            for a in range(8):queue.append(tick(u,f,h,t,a))
        return -1
    answer=[]
    for a in range(8):
        first=tick(p,fuel,health,steps,a)
        if first not in cache:cache[first]=after(first)
        answer.append(cache[first])
    return tuple(answer)


def math_check(out):
    rng=random.Random(52001)
    manual=[(("..B",),(2,0),(0,0),2,1,0,2),
            ((".FB",),(2,0),(0,0),1,1,0,2),
            ((".RB",),(2,0),(0,0),2,1,1,3),
            (("F.B",),(2,0),(0,0),1,2,0,5),
            ((".#","#B"),(1,1),(0,0),4,2,0,6),
            (("..",".B"),(1,1),(0,0),1,1,1,2),
            (("R.F","..B"),(2,1),(0,0),3,1,1,3)]
    scenarios=list(manual)
    for i in range(240):
        w=rng.randint(2,5);h=rng.randint(2,5)
        cells=[rng.choices(".#FR",weights=(62,25,7,6))[0] for _ in range(w*h)]
        p,g=rng.sample(range(w*h),2);cells[p]=rng.choice("..FR");cells[g]="B"
        grid=tuple("".join(cells[y*w:(y+1)*w]) for y in range(h))
        t=i%2
        scenarios.append((grid,(g%w,g//w),(p%w,p//w),rng.randint(1,7),rng.randint(1,5),t,t+rng.randint(1,10)))
    count=0;finite=0
    for i,(grid,goal,p,f,h,t,cap) in enumerate(scenarios):
        actual=Oracle(grid,goal).options(p,f,h,t,cap)
        exact=reference(grid,goal,p,f,h,t,cap)
        record=dict(id=i,grid=grid,p=p,f=f,h=h,step=t,limit=cap,oracle=actual,bfs=exact)
        append(out/"cases.jsonl",record)
        if actual!=exact:raise ValueError(record)
        count+=8;finite+=sum(v>=0 for v in actual)
    line=list("."*202);line[1]="R";line[90]=line[180]="F";line[201]="B"
    grid=("".join(line),);goal=(201,0);agent=Oracle(grid,goal)
    options=agent.options((0,0),100,2,0,210)
    # One initial failed NORTH, then 201 EASTs yields the earliest possible even arrival at R.
    # An immediate EAST must re-enter R at an even step, earliest at t=4.
    expected=tuple(204 if a is Move.EAST else 202 for a in MOVES)
    tight=agent.options((0,0),100,2,0,202)
    expected_tight=tuple(-1 if a is Move.EAST else 202 for a in MOVES)
    level=Level.parse("parity\n100 2\n"+"A"+grid[0][1:]);env=Environment(level,limit=210)
    env.step(Move.NORTH)
    for _ in range(201):env.step(Move.EAST)
    append(out/"cases.jsonl",dict(id="long-parity",grid=grid,oracle=options,analytic=expected,native=env.status.name,
                                  steps=env.steps,repairs=env.repairs,refuels=env.refuels))
    if options!=expected or tight!=expected_tight or env.status is not Status.SUCCESS or env.steps!=202:
        raise ValueError((options,tight))
    write(out/"result.json",dict(small_scenarios=len(scenarios),option_values=count,finite=finite,
          exact_mismatches=0,long_parity=options,long_tight=tight,long_native=env.steps,rows_sha=sha(out/"cases.jsonl")))


def replay(out):
    for file,want in PINS.items():
        if sha(file)!=want:raise ValueError(file)
    source=read_lines(TRAIN);roles=json.loads(SPLIT.read_text(encoding="utf-8"))
    witness={r["name"]:r["path"] for r in read_lines(PATHS)}
    rows=[]
    for family in sorted({r["family"] for r in source}):
        cohort=[r for r in source if r["family"]==family and roles[r["name"]]=="fit"]
        rows.extend(sorted(cohort,key=lambda r:hashlib.sha256(("52001/"+r["name"]).encode()).digest())[:10])
    if len(rows)!=100:raise ValueError("wrong diagnostic panel")
    write(out/"maps.json",dict(files={p.name:v for p,v in PINS.items()},names=[r["name"] for r in rows]))
    steps=witness_steps=waited=0
    for row in rows:
        level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
        env=Environment(level);teacher=Oracle(level.grid,level.goal);trace=[];opts=[];prior=None
        path=witness[row["name"]];length=len(path)-1;checks=[]
        for i,coords in enumerate(path[:-1]):
            if env.position!=tuple(coords) or env.status is not Status.RUNNING:raise ValueError("invalid witness prefix")
            x,y=env.position;nx,ny=path[i+1];a=MOVES.index(Move((nx-x,ny-y)))
            values=teacher.options(env.position,env.fuel,env.health,env.steps,env.limit)
            if not (1<=values[a]<=length-i):raise ValueError((row["name"],i,a,values))
            checks.append(dict(i=i,p=env.position,action=a,remaining=length-i,q=values))
            env.step(MOVES[a])
        append(out/"witness.jsonl",dict(name=row["name"],steps=env.steps,status=env.status.name,checks=checks))
        if env.status is not Status.SUCCESS or env.steps!=length:raise ValueError("witness did not finish")
        env.reset()
        while env.status is Status.RUNNING:
            values=teacher.options(env.position,env.fuel,env.health,env.steps,env.limit)
            alive=[v for v in values if v>=0]
            if not alive:raise ValueError((row["name"],env.steps,"unexpected dead end"))
            best=min(alive)
            if prior is not None and best!=prior-1:raise ValueError((row["name"],env.steps,prior,best))
            ties=[i for i,v in enumerate(values) if v==best]
            legal=[i for i in ties if destination(level.grid,env.position,MOVES[i]) is not None]
            a=(legal or ties)[0];prior=best
            opts.append(dict(p=env.position,f=env.fuel,h=env.health,t=env.steps,q=values));trace.append(str(a))
            env.step(MOVES[a]);waited+=not env.moved
        optimal=min(v for v in opts[0]["q"] if v>=0)
        result=dict(name=row["name"],family=row["family"],status=env.status.name,steps=env.steps,
                    start_optimal=optimal,witness=length,refuels=env.refuels,repairs=env.repairs,moves="".join(trace),teacher=opts)
        append(out/"episodes.jsonl",result)
        if env.status is not Status.SUCCESS or env.steps!=optimal or env.steps>length:raise ValueError(row["name"])
        steps+=env.steps;witness_steps+=length
    write(out/"result.json",dict(maps=100,successes=100,physical_steps=steps,witness_steps=witness_steps,
                                 forced_waits=waited,trace_sha=sha(out/"episodes.jsonl"),witness_sha=sha(out/"witness.jsonl"),
                                 split=sha(out/"maps.json")))


def main():
    parser=argparse.ArgumentParser();parser.add_argument("tag",choices=("D-MATH","D-REPLAY"));tag=parser.parse_args().tag
    out=HERE/"runs"/tag;out.mkdir(parents=True,exist_ok=False)
    write(out/"inputs.json",dict(tag=tag,time=time.time(),seed=52001,source={p:sha(HERE/p) for p in
          ("check_oracle.py","oracle52.py","teacher52.cpp","teacher52.dll","oracle-method.md")}))
    if tag=="D-MATH":math_check(out)
    else:replay(out)


if __name__=="__main__":main()
