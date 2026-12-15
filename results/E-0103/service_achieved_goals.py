"""Найти собственные достигнутые цели, до которых нельзя доехать геометрически кратчайшим путём."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import torch

from achieved34_train import OUT as TRIPS
from achieved_inventory import OUT as OLD
from archive_achieved_peak import PARENT
from frontier_data import FOLDER, register_row, shape
from maze.grid import destination, wave
from maze.interface import Move
from orientation_exploration import collect
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from refresh_native_inventory import OUT as NATIVE
from teacher_fork_probe import drive

OUT=HERE/"service-achieved-goals"


def geodesic_arrivals(row):
    grid=tuple(row["grid"])
    start=course.locate(grid,"A")
    distances={p:d for p,d,_ in wave(grid,[start])}
    period=course.CourseRide(row).env.health_period
    states={start:((row["fuel"],row["health"]),)}
    reachable={start}
    for pos,d in sorted(distances.items(),key=lambda z:z[1]):
        if pos==start: continue
        x,y=pos
        tile=grid[y][x]
        options=set()
        for move in Move:
            dx,dy=move.value
            prev=(x-dx,y-dy)
            if distances.get(prev)!=d-1 or prev not in states or destination(grid,prev,move)!=pos: continue
            for f,h in states[prev]:
                reachable.add(pos)
                stock=(100 if tile=="F" else f-1,100 if tile=="R" else h-int(d%period==0))
                if min(stock)>0: options.add(stock)
        if options:
            states[pos]=[v for v in options if not any(w!=v and w[0]>=v[0] and w[1]>=v[1] for w in options)]
    return distances,reachable


def observe(row,records):
    seen={}
    for j,r in enumerate(records):
        env=course.CourseRide(row)
        for i,a in enumerate(r["commands"],1):
            assert env.step(int(a))[1]==(i==r["steps"])
            pos=env.env.position
            if row["grid"][pos[1]][pos[0]]=="." and (pos not in seen or i<seen[pos][1]):
                seen[pos]=(j,i)
        assert env.record()==r
    return seen


def finish(row,pos,d,source,idx,tag):
    grid=[list(s) for s in row["grid"]]
    original=course.locate(row["grid"],"B")
    grid[original[1]][original[0]]="."
    grid[pos[1]][pos[0]]="B"
    r=register_row(dict(row,name=f"{row['name']}-service-goal-{tag}-{pos[0]}-{pos[1]}",parent=row["name"],
                        shortest=d,grid=["".join(s) for s in grid]))
    assert r is not None and r["geometry"]==shape(r["grid"])==row["geometry"]
    j,n=idx
    env=course.CourseRide(r)
    for i,a in enumerate(source[j]["commands"][:n],1): assert env.step(int(a))[1]==(i==n)
    ride=env.record()
    assert ride["success"] and ride["shortest"]==r["feasible_length"] and ride["steps"]==n
    return dict(task=r,record=ride,source_index=j,prefix_length=n,geometric=d)


def choose(row,records):
    seen=observe(row,records)
    dist,safe=geodesic_arrivals(row)
    horizon=min(row["fuel"],row["health"]*course.CourseRide(row).env.health_period)
    hard=sorted(p for p in seen if p not in safe)
    controls={p for p in seen if p in safe and dist[p]>horizon}
    assert all(dist[p]>horizon for p in hard)
    rng=random.Random("E103-physical-reached-service/"+row["geometry"])
    rng.shuffle(hard)
    checked=[]
    eligible=[]
    for p in hard[:12]:
        h=finish(row,p,dist[p],records,seen[p],"hard")
        f=h["record"]["shortest"]
        assert f>dist[p]
        checked.append(h)
        for c in sorted(controls):
            if abs(dist[c]-f)<=2: eligible.append((abs(dist[c]-f),rng.random(),len(checked)-1,c))
    chosen=[]
    taken=set()
    for cost,u,index,c in sorted(eligible):
        if index in taken or c not in controls: continue
        s=finish(row,c,dist[c],records,seen[c],"safe")
        assert s["record"]["shortest"]==dist[c] and s["record"]["refuels"]+s["record"]["repairs"]>0
        h=checked[index]
        assert h["record"]["refuels"]+h["record"]["repairs"]>0
        chosen.append(dict(hard=h,safe=s,length_gap=cost))
        taken.add(index)
        controls.remove(c)
        if len(chosen)==2: break
    return dict(distinct_cells=len(seen),unattainable_on_shortest=len(hard),verified_hard=checked,pairs=chosen)


def main():
    torch.set_num_threads(1)
    old=[r for group in read(OLD/"train.json").values() for r in group]
    src=read(OLD/"sources.json")
    excluded=sum(r["feasible_length"]>src[r["task_id"]]["geometric"] for r in old)
    assert len(old)==1865 and excluded==0
    spec=dict(driver=digest(Path(__file__)),online34=digest(PARENT/"weights.pt"),source_train=digest(TRIPS/"result.json"),
              archived_native=digest(NATIVE/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              original_achieved=digest(OLD/"train.json"),old_count=len(old),old_mandatory_detour=excluded,
              design="The 1865 earlier hindsight goals all have feasible length equal to the geometric minimum. On each native960 training parent, replay the 1+8 actual online34 trips and its shortest observed native success from the 680-map archive when available. On each of the 40 held parents use fresh independent frozen34 1+8 trips only for assessment. At every reached floor cell identify whether any geometric shortest path is viable with native stocks, propagating nondominated stocks along increasing geometric layers. Treat arrival as potential finish before resource exhaustion. Independently validate up to 12 seeded difficult endpoints per parent with the ordinary shortest_finish evaluator and physical replay. Pair up to two with distinct reached same-parent endpoints that also require service but have a safe geodesic. Match native feasible lengths exactly first, else within two moves. Hold original A, resources, walls and services fixed. No witness is passed to the online actor.",
              gate="Open a matched curriculum of own actually reached difficult vs safe service goals only with paired examples on >=35 native training geometries in >=4 families and >=5 held geometries in >=3 families. If the held set is insufficient, report the gap before any new design.")
    course.register(OUT/"registration.json",spec)
    inv=read(NATIVE/"result.json")["best"]
    labels=read(TRIPS/"result.json")["labels"]
    net=Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    totals={}
    sources={}
    geometries={}
    fixed={shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev")}
    for split in ("train","probe"):
        counts=Counter()
        by=defaultdict(Counter)
        cases={}
        geometries[split]=set()
        for row in sorted(read(FOLDER/(split+".json"))["native"],key=lambda r:r["task_id"]):
            if (HERE/"verified-target.json").exists(): return
            tid=row["task_id"]
            f=OUT/split/(tid+".json")
            if not f.exists():
                if split=="train":
                    tape=TRIPS/"cases"/(tid+".json")
                    assert labels[tid]["tape"]==digest(tape)
                    d=read(tape)
                    records=[d["greedy"],*d["sampled"]]
                    if tid in inv: records.append(inv[tid]["record"])
                else:
                    tape=OUT/"held-trips"/(tid+".json")
                    if not tape.exists():
                        _,g=drive(net,course.CourseRide(row),{})
                        rr=collect(net,row,[f"E103-service-goals/{tid}/{i}" for i in range(8)])
                        course.register(tape,[g,*rr])
                    records=read(tape)
                course.register(f,dict(parent=tid,source=digest(tape),**choose(row,records)))
            doc=read(f)
            assert doc["parent"]==tid and row["geometry"] not in fixed
            geometries[split].add(row["geometry"])
            cases[tid]=digest(f)
            for c in (counts,by[row["family"]]):
                c.update(parents=1,hard_cells=doc["unattainable_on_shortest"],parents_with_hard=doc["unattainable_on_shortest"]>0,
                         hard_checked=len(doc["verified_hard"]),paired_parents=bool(doc["pairs"]),pairs=len(doc["pairs"]),
                         exact=sum(p["length_gap"]==0 for p in doc["pairs"]))
        sources[split]=cases
        totals[split]=dict(counts=counts,families=by)
        print("Service hindsight",split,dict(counts),flush=True)
    assert geometries["train"].isdisjoint(geometries["probe"])
    a,b=totals["train"],totals["probe"]
    gate=a["counts"]["paired_parents"]>=35 and sum(c["paired_parents"]>0 for c in a["families"].values())>=4 and b["counts"]["paired_parents"]>=5 and sum(c["paired_parents"]>0 for c in b["families"].values())>=3
    course.register(OUT/"inventory.json",dict(registration=digest(OUT/"registration.json"),totals=totals,cases=sources,eligible=gate))
    print("Physical service goals course eligibility",gate,flush=True)


if __name__=="__main__": main()
