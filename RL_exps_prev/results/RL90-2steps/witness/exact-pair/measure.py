"""Training-only comparison of shortest approaches to generator witnesses and nearest services."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]/"diplom-rl90"
sys.path.insert(0,str(LAB/"survey"))
import torch
from clone_wave4 import MOVES,env_for
from global_atlas import parent,ROOT
from grouped_search import clone
from maze.environment import Status
from maze.grid import destination,locations,wave

MODES=("base","nearestF","witnessF","nearestFirst","witnessFirst","otherF","witnessChain")


def labels(row):
    grid=row["grid"]
    points={symbol:tuple(sorted(locations(grid,symbol))) for symbol in "ABFR"}
    A,=points["A"]
    B,=points["B"]
    dist={p:{q:n for q,n,_ in wave(grid,[p])} for group in points.values() for p in group}
    first="F" if row["fuel"]<row["health"] else "R"
    second="R" if first=="F" else "F"
    small,big=sorted([row["fuel"],row["health"]])
    d1=small-row["first_witness_margin"]
    leg=big-d1-row["second_witness_margin"]
    direct=dist[A][B]
    pairs=[]
    for p in points[first]:
        for q in points[second]:
            decoys=(set(points["F"])|set(points["R"]))-{p,q}
            if dist[A][p]!=d1 or dist[p][q]!=leg:continue
            if not (4<=d1<=min(27,direct//2) and d1+dist[B][p]>=direct+2):continue
            if not (4<=leg<=43 and big<min(direct,100) and dist[B][q]+leg<=99 and dist[B][q]<=93):continue
            if all(dist[A][d]>=4 and dist[A][d]+dist[B][d]>direct for d in decoys):
                pairs.append((p,q))
    assert pairs and direct==row["direct"],row["name"]
    return points,dist,pairs,first


def measure(row):
    points,dist,pairs,first=labels(row)
    # Where several reconstructions fit every disclosed training field, use a
    # fixed tie-break and retain all of them for sensitivity checks.
    p,q=pairs[0]
    fuel=p if first=="F" else q
    other_fuel=next(z for z in points["F"] if z!=fuel)
    grid=row["grid"]
    env=env_for(row)
    stack=[(env,(None,None),b"",MODES,0)]
    logs={}
    def phase_after(phase,position):
        return phase+1 if phase<2 and position==(p,q)[phase] else phase
    while stack:
        env,pair,actions,active,phase=stack.pop()
        while env.status==Status.RUNNING:
            v=env.view
            base=parent().adjust(v,pair)
            groups={}
            targets={"nearestF":points["F"],"witnessF":(fuel,),"nearestFirst":points[first],
                     "witnessFirst":(p,),"otherF":(other_fuel,),"witnessChain":(p if phase==0 else q,)}
            for mode in active:
                steer=phase<2 if mode=="witnessChain" else mode!="base" and not(env.repairs or env.refuels)
                if steer:
                    targets_now=targets[mode]
                    current=min(dist[z][v.position] for z in targets_now)
                    allowed=[a for a,m in enumerate(MOVES)
                             if (nxt:=destination(grid,v.position,m)) is not None and
                             min(dist[z][nxt] for z in targets_now)==current-1]
                    assert allowed,(mode,v.position,targets_now)
                    a=max(allowed,key=lambda j:(base[j],-j))
                else:a=int(base.argmax())
                groups.setdefault(a,[]).append(mode)
            next_pair=v.fuel_distance,v.repair_distance
            choices=list(groups.items())
            for a,others in choices[1:]:
                side=clone(env)
                side.step(MOVES[a])
                stack.append((side,next_pair,actions+bytes([a]),others,phase_after(phase,side.position)))
            a,active=choices[0]
            env.step(MOVES[a])
            actions+=bytes([a])
            phase=phase_after(phase,env.position)
            pair=next_pair
        for mode in active:
            logs[mode]=dict(outcome=env.status.name,actions=actions.hex(),steps=env.steps,
                            repairs=env.repairs,refuels=env.refuels)
    return dict(geometry=row["geometry"],id=row["name"],tier=row["tier"],first_type=first,
                pairs=pairs,initial_fuel=row["fuel"],initial_health=row["health"],runs=logs)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("start",type=int)
    ap.add_argument("end",type=int)
    a=ap.parse_args()
    assert 500<=a.start<a.end<=700
    torch.set_num_threads(1)
    src=ROOT/"results/E-0016/data/train.jsonl"
    raw=src.read_bytes().splitlines()
    folder=HERE/"traces"
    folder.mkdir(exist_ok=True)
    stamp=sha256(Path(__file__).read_bytes()).hexdigest()
    for i in range(a.start,a.end):
        path=folder/f"{i:04}.json"
        if path.exists():
            assert json.loads(path.read_bytes())["program"]==stamp
            continue
        result=measure(json.loads(raw[i]))
        result["program"]=stamp
        tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(result,separators=(",",":")),encoding="utf8")
        tmp.replace(path)
        if (i+1-a.start)%25==0:print(i+1,flush=True)


if __name__=="__main__":main()
