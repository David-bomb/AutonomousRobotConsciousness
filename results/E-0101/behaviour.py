"""Период положения и команд перед отказом на dev и ступени обхода. Только разработка."""
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def load(p):
    return json.loads(p.read_bytes())


def signature(ride,grid):
    h,w=len(grid),len(grid[0])
    x,y=next((line.index("A"),y) for y,line in enumerate(grid) if "A" in line)
    history=[]
    for cmd in ride["commands"]:
        dx,dy=MOVES[int(cmd)]
        a,b=x+dx,y+dy
        if 0<=a<w and 0<=b<h and grid[b][a]!="#" and (not dx or not dy or (grid[y][a]!="#" and grid[b][x]!="#")):
            x,y=a,b
        history.append((x,y,cmd))
    if len(history)>=8 and len({(a,b) for a,b,_ in history[-8:]})==1:
        return "stationary_8"
    for period in range(2,9):
        span=max(3,(8+period-1)//period)*period
        if len(history)>=span and history[-span:]==history[-period:]*(span//period):
            return f"position_action_period_{period}"
    return "no_short_cycle_confirmed"


def describe(rides,grids):
    losses=[r for r in rides if not r["success"]]
    return dict(n=len(rides),finishes=len(rides)-len(losses),failed=len(losses),
                last_moves=dict(Counter(signature(r,grids[r["name"]]) for r in losses)),
                depleted=dict(Counter(r["status"] for r in losses)),
                services_on_failure=dict(Counter(r["services"] or "none" for r in losses)),
                collision_fraction=sum(r["bumps"] for r in rides)/sum(r["steps"] for r in rides))


def main():
    selected=[(f.parent.parent.name,f) for f in HERE.glob("*/dev/rides.json")]
    selected.extend((f"retention-{f.parents[1].name}",f) for f in sorted((HERE/"sarsa-retention-low").glob("b*-s3*/stage/rides.json")))
    grids={}
    for file in ("E-0018/data/dev.jsonl","E-0095/data/stage.jsonl"):
        for line in (HERE.parent/file).read_bytes().splitlines():
            r=json.loads(line)
            grids[r["name"]]=r["grid"]
    stats={name:describe(load(path),grids) for name,path in selected}
    out=HERE/"behaviour.json"
    out.write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
    print(len(stats),"sets",stats.get("retention-b010-s3-n160-r1",{}))


if __name__=="__main__":
    main()
