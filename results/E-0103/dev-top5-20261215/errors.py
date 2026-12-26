"""Разбор уже выбранных команд без вызова политики и без шагов симулятора."""
from collections import Counter
import json
from itertools import combinations
from pathlib import Path
import sys

from freeze import DEV, EXP, ROOT, OUT, obj, sha, save_once, require

sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"results/E-0101"))
from maze.grid import cell, destination, wave
from maze.interface import Move
from maze.levels import Level
from maze.memory import CellMemory
from route_length import shortest_finish

MOVES = tuple(Move)
MODEL_IDS = [f"M{i}" for i in range(1,6)]
SEAL = "37850df97e0ffd6d272aa9ac9f2211761589ff96f4a9742b93f685ea5c9b6b4e"


def selected():
    require(sha(OUT/"selection.json")==SEAL, "selection.json")
    spec = obj(OUT/"selection.json")
    require(spec["code"]==sha(OUT/"freeze.py"),"selection code")
    require(all(sha(ROOT/k)==a for k,a in spec["source"].items()),"source hashes")
    require(spec["protocol"]["actions"]==[m.name for m in MOVES], "actions")
    require([c["id"] for c in spec["checkpoints"]]==MODEL_IDS,"identities")
    return spec


def level(row):
    return Level.parse("\n".join([row["name"], f"{row['fuel']} {row['health']}", *row["grid"]]))


def facts(row):
    lv=level(row)
    width,height=len(lv.grid[0]),len(lv.grid)
    dist={p:d for p,d,_ in wave(lv.grid,[lv.goal])}
    shortest=dist[lv.start]
    feasible=shortest_finish(lv,8*width*height,2)
    if feasible is None:
        kind="unreachable"
    elif shortest<=min(lv.fuel,2*lv.health):
        kind="optional"
    elif feasible==shortest:
        kind="on_path"
    else:
        require(feasible>shortest, "path length")
        kind="detour"
    return dict(name=row["name"],family=row.get("family",""),kind=kind,geometric=shortest,feasible=feasible,
                width=width,height=height),lv,dist


def explain(t,desc,lv,dist):
    # All observations are reconstructed AFTER the ride, from the immutable command string.
    trace=t["commands"]
    require(len(trace)==t["steps"]>0 and set(trace)<=set("01234567"), "tape")
    pos=lv.start
    visited={pos}
    g=lv.grid
    services={(x,y):v for y,line in enumerate(g)for x,v in enumerate(line) if v in "FR"}
    memory=CellMemory(desc["width"],desc["height"],services)
    seen={}
    last=moved=loop=None
    collisions=0
    touches=Counter()
    first_service={}
    first_close=None
    nearest=dist[pos]
    for j,ch in enumerate(trace):
        x,y=pos
        window=tuple("".join(cell(g,i,k) for i in range(x-1,x+2)) for k in range(y-1,y+2))
        if loop is None:
            # At a fixed position, window, goal vector and public station distances are constant.
            key=(pos,last,moved,memory.update(pos,window))
            if key in seen:
                i=seen[key]
                period=j-i
                require(trace[i:-period]==trace[j:], "repeated view, different decisions")
                loop={"prefix":i,"period":period,"position":list(pos),"tail":len(trace)-j}
            else:
                seen[key]=j
        if dist[pos]==1 and first_close is None:
            first_close=j
        last=MOVES[int(ch)]
        target=destination(g,pos,last)
        moved=target is not None
        if moved:
            pos=target
            visited.add(pos)
            if pos in services:
                label=services[pos]
                touches[label]+=1
                first_service.setdefault(label,j+1)
        else:
            collisions+=1
        nearest=min(nearest,dist[pos])
        require(pos!=lv.goal or j+1==len(trace), "commands after finish")
    ok=t["status"]=="SUCCESS"
    require(ok==(pos==lv.goal)==bool(t["success"]), "finish")
    require((collisions,touches["F"],touches["R"])==(t["bumps"],t["refuels"],t["repairs"]), "visits")
    require(not ok or loop is None,"success after repeated observation")
    require(not ok or desc["feasible"]<=len(trace),"length")
    return dict(name=desc["name"],family=desc["family"],kind=desc["kind"],status=t["status"],
                steps=t["steps"],first=int(trace[0]),bumps=collisions,distinct_positions=len(visited),
                first_service=first_service,visits=dict(touches),end=list(pos),nearest=nearest,final_distance=dist[pos],
                reached_one_move=first_close,loop=loop)


def summary(rows):
    failures=[t for t in rows if t["status"]!="SUCCESS"]
    group=Counter(t["kind"] for t in rows)
    won=Counter(t["kind"] for t in rows if t["status"]=="SUCCESS")
    loops=[t for t in failures if t["loop"]]
    return dict(n=len(rows),outcomes=dict(Counter(t["status"]for t in rows)),
                groups={k:dict(n=group[k],wins=won[k]) for k in sorted(group)},
                steps=sum(t["steps"] for t in rows),
                win_steps=sum(t["steps"] for t in rows if t["status"]=="SUCCESS"),
                failures=len(failures),bump_failures=sum(t["bumps"]>0 for t in failures),
                loop_failures=len(loops),moving_loops=sum(t["loop"]["period"]>1 for t in loops),
                loop_steps_after_repeat=sum(t["loop"]["tail"] for t in loops),
                near_misses=sum(t["reached_one_move"] is not None for t in failures),
                never_serviced=sum(not t["visits"] for t in failures),
                empty_without_refuel=sum(t["status"]=="EMPTY" and "F" not in t["visits"] for t in failures),
                broken_without_repair=sum(t["status"]=="BROKEN" and "R" not in t["visits"] for t in failures))


def analyse(bank,tapes):
    names=[row["name"] for row in bank]
    require(len(names)==len(set(names))==100 and list(tapes)==MODEL_IDS,"bank or selection")
    material={row["name"]:facts(row)for row in bank}
    details={}
    index={}
    for tag in MODEL_IDS:
        byname={t["name"]:t for t in tapes[tag]}
        require(len(tapes[tag])==len(byname)==100 and set(names)==byname.keys(),tag)
        index[tag]=byname
        details[tag]=[explain(byname[k],*material[k])for k in names]
    table={}
    for i,k in enumerate(names):
        rows=[details[tag][i]for tag in MODEL_IDS]
        table[k]=dict(**material[k][0],wins=sum(t["status"]=="SUCCESS" for t in rows),
                      same_tape=len(set(index[tag][k]["commands"]for tag in MODEL_IDS))==1,
                      same_failure=len(set(t["status"] for t in rows))==1 and rows[0]["status"]!="SUCCESS",
                      outcomes=[t["status"] for t in rows],loops=sum(t["loop"]is not None for t in rows),
                      no_service=all(not t["visits"] for t in rows))
    failed=[v for v in table.values()if v["wins"]==0]
    pairs={}
    for a,b in combinations(MODEL_IDS,2):
        pairs[f"{a}-{b}"]=dict(same_commands=sum(index[a][k]["commands"]==index[b][k]["commands"]for k in names),
                                a_only=sum(index[a][k]["success"] and not index[b][k]["success"]for k in names),
                                b_only=sum(index[b][k]["success"] and not index[a][k]["success"]for k in names))
    return dict(selection=SEAL,code=sha(Path(__file__)),summaries={k:summary(v)for k,v in details.items()},
                count_by_wins={str(n):sum(v["wins"]==n for v in table.values())for n in range(6)},
                common_failures=dict(n=len(failed),same_tape=sum(t["same_tape"]for t in failed),
                    no_service=sum(t["no_service"] for t in failed),same_status=sum(t["same_failure"]for t in failed),
                    all_loop=sum(t["loops"]==5 for t in failed),by_kind=dict(Counter(t["kind"] for t in failed)),
                    by_family=dict(Counter(t["family"] for t in failed))),
                pairs=pairs,maps=table,details=details)


def dev():
    spec=selected()
    require(spec["dev"]==sha(DEV),"dev")
    rows=[json.loads(v) for v in DEV.read_bytes().splitlines()if v]
    tapes={}
    for z in spec["checkpoints"]:
        f=EXP/z["point"]/"dev/rides.json"
        require(sha(f)==z["tape"] and sha(EXP/z["point"]/"weights.pt")==z["weights"],z["id"])
        tapes[z["id"]]=obj(f)
    result=analyse(rows,tapes)
    reference=obj(EXP/"service-analysis-20261213/definitions.json")
    require(reference["dev"]==spec["dev"],"dev definitions")
    for k,item in reference["maps"].items():
        require(all(result["maps"][k][key]==value for key,value in item.items()), k)
    result.update(split="dev E-0018",bank=spec["dev"])
    save_once(OUT/"dev-errors.json",result)
    print("verified saved dev tapes",result["count_by_wins"],result["common_failures"])
    for k,v in result["summaries"].items():print(k,v)


if __name__=="__main__":
    require(sys.argv[1:]==[],"Analysis of stored dev records only")
    dev()
