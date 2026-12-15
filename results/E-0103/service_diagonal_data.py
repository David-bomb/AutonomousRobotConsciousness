"""Парный учебный банк из реальных финишей. Новые команды получают только из текущего окна и записи двух ходов."""
from collections import Counter
from pathlib import Path
import sys

from frontier_data import FOLDER,shape
from iterated_native_data import NEW, OUT as SOURCE
from policy_impl import MOVES
from protocol import HERE,course,digest,read
from repeated_ride_data import CHUNK,write_shard
from trace_loops import OUT as TRACES

OUT=HERE/"service-diagonal"
CANDIDATES=tuple(tuple(next((i for i,m in enumerate(MOVES) if i>=4 and m.value==(a.value[0]+b.value[0],a.value[1]+b.value[1])),None)
                       for b in MOVES[:4]) for a in MOVES[:4])


def combine(view,a,b):
    if a>=4 or b>=4: return None
    d=CANDIDATES[a][b]
    if d is None: return None
    def tile(i):
        x,y=MOVES[i].value
        return view.window[1+y][1+x]
    if tile(a) not in ".A" or tile(b) in "#?" or tile(d) in "#?": return None
    return d


def replay(row,source):
    raw=course.CourseRide(row)
    alt=course.CourseRide(row)
    commands=source["commands"]
    i=0
    switches=0
    raw_sites=[]
    alt_sites=[]
    def step(sim,a,sites):
        p=sim.view().position
        _,end=sim.step(a)
        v=sim.view()
        if p!=v.position and v.window[1][1] in "FR": sites.append(v.position)
        return end
    while i<len(commands):
        assert raw.view().position==alt.view().position
        v=alt.view()
        a=int(commands[i])
        d=combine(v,a,int(commands[i+1])) if i+1<len(commands) else None
        assert step(raw,a,raw_sites)==(i+1==len(commands))
        i+=1
        if d is not None:
            assert step(raw,int(commands[i]),raw_sites)==(i+1==len(commands))
            i+=1
            switches+=1
        terminal=step(alt,a if d is None else d,alt_sites)
        assert terminal==(i==len(commands)) and raw.view().position==alt.view().position
    assert raw.record()==source
    result=alt.record()
    assert result["steps"]+switches==source["steps"] and raw_sites==alt_sites
    assert all(result[k]==source[k] for k in ("name","success","shortest","services","refuels","repairs","bumps"))
    assert result["success"] and result["actual_return"]+1e-10>=source["actual_return"]
    return result,switches


def inspect():
    spec=dict(code=digest(Path(__file__)),packer=digest(HERE/"repeated_ride_data.py"),train=digest(FOLDER/"train.json"),
              sources=digest(SOURCE/"banks.json"),previous=digest(TRACES/"result.json"),additional=digest(NEW/"complete.json"),
              method="Only recorded successful train rides, no target search. Greedy left-to-right substitution of two adjacent perpendicular cardinal moves by one diagonal from the same observation when both support cells are visible and open. Do not remove station visits. Reconstruct from A in simulator, recompute actual reward, input and every action in eight physical orientations.",
              gate="At least 100 shorter train rides. Same service positions in the same order, all 655 physical wins retained. No evaluation data or service stock labels used in training.")
    course.register(OUT/"data-registration.json",spec)
    tasks={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    ordered=read(SOURCE/"banks.json")
    ids=ordered["old"]+ordered["added"]
    assert len(set(ids))==len(ids)==655
    added=read(NEW/"complete.json")["additional_native"]
    counts=Counter()
    cases={}
    for tid in ids:
        x=tasks[tid]
        assert "train" in x["name"]
        source=added[tid]["native"] if tid in added else read(TRACES/"cases"/(tid+".json"))["raw"]
        proposed,n=replay(x,source)
        assert n==sum(int(c)>=4 for c in proposed["commands"])-sum(int(c)>=4 for c in source["commands"])
        counts.update(maps=1,shorter=int(n>0),saved=n,raw=source["steps"],new=proposed["steps"],
                      with_service=int(bool(source["services"]) and n>0),prior_diagonals=sum(int(c)>=4 for c in source["commands"]),
                      prior_return=source["actual_return"],new_return=proposed["actual_return"])
        cases[tid]=proposed
    course.register(OUT/"traces.json",cases)
    result=dict(registration=digest(OUT/"data-registration.json"),tapes=digest(OUT/"traces.json"),stats=counts,eligible=counts["shorter"]>=100)
    course.register(OUT/"diagnosis.json",result)
    print(result,flush=True)


def pack():
    d=read(OUT/"diagnosis.json")
    assert d["eligible"] and d["registration"]==digest(OUT/"data-registration.json") and d["tapes"]==digest(OUT/"traces.json")
    spec=read(OUT/"data-registration.json")
    assert spec["code"]==digest(Path(__file__)) and spec["packer"]==digest(HERE/"repeated_ride_data.py") and spec["train"]==digest(FOLDER/"train.json")
    tasks={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    ids=read(SOURCE/"banks.json")
    order=ids["old"]+ids["added"]
    success={k:[v] for k,v in read(OUT/"traces.json").items()}
    assert set(order)==set(success)
    excluded={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    parts=[]
    for i in range(0,len(order),CHUNK):
        if (HERE/"verified-target.json").exists(): return
        path=OUT/"shards"/f"{i:04d}.npz"
        marker=path.with_suffix(".json")
        if not marker.exists():
            course.register(marker,write_shard(path,order[i:i+CHUNK],tasks,success,excluded))
        meta=read(marker)
        assert digest(path)==meta["sha"] and meta["ids"]==order[i:i+CHUNK]
        parts.append(dict(path=path.name,**meta))
        if i%80==0: print(i,len(order),flush=True)
    total=sum(x["states"] for x in parts)
    assert total==8*d["stats"]["new"]
    course.register(OUT/"data.json",dict(stats=d["stats"],shards=parts,states=total,source=digest(OUT/"diagnosis.json")))
    print("verified physical training observations",total,flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["--pack"]: pack()
    elif not sys.argv[1:]: inspect()
    else: raise SystemExit("Use --pack or no arguments")
