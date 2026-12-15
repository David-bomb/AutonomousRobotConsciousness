"""Audit only recorded command strings against E18 horizon, movement and counters."""
from collections import Counter
import hashlib
import json
from pathlib import Path

RESULTS = Path("C:/Users/David/University/Diplom/results")
EXP = RESULTS / "E-0049"
MOVES = [(0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)]


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outcome(case, commands):
    grid = case["grid"]
    h, w = len(grid), len(grid[0])
    x,y = next((x,y) for y,row in enumerate(grid) for x,t in enumerate(row) if t=="A")
    fuel,health = case["fuel"],case["health"]
    status="RUNNING"
    refuels=repairs=steps=0
    for symbol in commands:
        if status!="RUNNING":
            break
        dx,dy=MOVES[int(symbol)]
        steps+=1
        fuel-=1
        health-=int(steps%2==0)
        if (0<=x+dx<w and 0<=y+dy<h and
                "#" not in (grid[y+dy][x+dx],grid[y+dy][x],grid[y][x+dx])):
            x+=dx
            y+=dy
            if grid[y][x]=="F":
                refuels+=1
                fuel=100
            elif grid[y][x]=="R":
                repairs+=1
                health=100
        if grid[y][x]=="B":
            status="SUCCESS"
        elif fuel==0:
            status="EMPTY"
        elif health==0:
            status="BROKEN"
        elif steps==8*h*w:
            status="LIMIT"
    return dict(status=status,steps=steps,refuels=refuels,repairs=repairs,success=int(status=="SUCCESS"))


def check(case, record):
    actual=outcome(case,record["moves"])
    return {k:[record[k],v] for k,v in actual.items() if k in record and record[k]!=v}


def main():
    dev=RESULTS/"E-0018/data/dev.jsonl"
    train=RESULTS/"E-0020/train-t01/train.jsonl"
    solo=RESULTS/"E-0042/runs/S01/singles.jsonl"
    assert digest(dev)=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    assert digest(train)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    assert digest(solo)=="e079c9dd2ccf670aa8a65499db43d480b8637314e0ba96fd86883c136493bee0"
    scenes={r["name"]:r for r in rows(dev)}
    training={r["name"]:r for r in rows(train)}
    registry=read(EXP/"runs/G-LOCK/registry.json")
    archived={}
    report={}
    errors=[]
    for k,item in registry.items():
        path=RESULTS/item["file"]
        assert digest(path)==item["sha"]
        data=rows(path)
        assert len(data)==100 and {r["name"] for r in data}==set(scenes)
        archived[k]={r["name"]:r["status"]=="SUCCESS" for r in data}
        report[k]=dict(status=Counter(r["status"] for r in data),lengths=Counter())
        for r in data:
            d=check(scenes[r["name"]],r)
            if d:
                errors.append(dict(source=k,name=r["name"],differences=d))
            if r["status"]=="LIMIT":
                report[k]["lengths"][r["steps"]]+=1
    ceilings={}
    for label,actors in (("four",list(registry)[:4]),("extended",list(registry))):
        union=sum(any(archived[k][n] for k in actors) for n in scenes)
        family=sum(max(sum(archived[k][n] for n in scenes if scenes[n]["family"]==f) for k in actors)
                   for f in {r["family"] for r in scenes.values()})
        ceilings[label]=dict(union=union,family=family)
    held=read(EXP/"runs/G-SCREEN/result.json")
    records=rows(solo)
    for row in records:
        for j,r in enumerate(row["routes"]):
            d=check(training[row["name"]],r)
            if d:
                errors.append(dict(source=f"T01-S01-{j}",name=row["name"],differences=d))
    labels={r["name"]:[v["success"] for v in r["routes"]] for r in records}
    fit_scores=[sum(labels[r["name"]][j] for r in records if r["subset"]=="fit") for j in range(4)]
    best=max(range(4),key=fit_scores.__getitem__)
    selected=fixed=g05=gains=losses=0
    assert len(held["rows"])==100 and {r["name"] for r in held["rows"]}=={r["name"] for r in records if r["subset"]=="held"}
    for r in held["rows"]:
        truth=labels[r["name"]]
        assert truth==r["outcomes"]
        sel=max(range(4),key=r["pred"].__getitem__)
        assert sel==r["choice"]
        selected+=truth[sel];fixed+=truth[best];g05+=truth[0]
        gains+=truth[sel]>truth[best];losses+=truth[sel]<truth[best]
    answer=dict(dev_rows=100*len(registry),t01_rows=4*len(records),ceilings=ceilings,
                screen=dict(fit=fit_scores,selected=selected,fixed=fixed,g05=g05,gains=gains,losses=losses),
                sources=report,mismatches=errors)
    out=Path(__file__).with_name("archive-horizons.json")
    with out.open("x",encoding="utf-8") as file:
        json.dump(answer,file,indent=2,ensure_ascii=False)
    print(ceilings,answer["screen"],"differences",len(errors),errors[:4])


if __name__=="__main__":
    main()
