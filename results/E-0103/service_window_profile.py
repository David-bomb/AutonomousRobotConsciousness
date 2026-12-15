"""Возможность заехать на станцию из текущего окна. Только учебные карты и записанные действия."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from frontier_data import FOLDER
from policy_impl import MOVES
from protocol import HERE,course,read,digest
from maze.grid import destination
from service_diagonal_data import OUT as BANK
from service_leader43_train import OUT as ACTORS,SOURCES

OUT=HERE/"window-service"


def observe(v,a):
    center=v.window[1][1] in "FR"
    offers=set()
    allowed=set()
    for i,m in enumerate(MOVES):
        z=destination(v.window,(1,1),m)
        if z is None:continue
        allowed.add(i)
        if v.window[z[1]][z[0]] in "FR":offers.add(i)
    return dict(visible=any(c in "FR" for row in v.window for c in row),
        center=center,near=bool(offers),choice=bool(offers and allowed-offers),accept=a in offers,hit=a not in allowed)


def describe(row,rec):
    env=course.CourseRide(row)
    states=set()
    keys={}
    for i,c in enumerate(rec["commands"]):
        v=env.view()
        if v not in states:
            info=observe(v,int(c))
            info["before"]=not env.services
            if info["visible"]:keys[i]=info
            states.add(v)
        assert env.step(int(c))[1]==(i+1==rec["steps"])
    assert env.record()==rec
    return keys


def categories(raw,indices):
    tile=raw["local"][indices][:,8:71].reshape(-1,9,7).argmax(-1)
    assert not (tile==0).any()
    directions=[(1+m.value[1])*3+1+m.value[0] for m in MOVES]
    open_=tile[:,directions]>1
    for i,m in enumerate(MOVES):
        x,y=m.value
        if x and y:open_[:,i]&=(tile[:,4+x]>1)&(tile[:,4+y*3]>1)
    offers=(tile[:,directions]>=5)&open_
    action=raw["action"][indices]
    rid=np.arange(len(indices))
    return dict(visible=(tile>=5).any(1),center=tile[:,4]>=5,near=offers.any(1),
        choice=offers.any(1)&(open_&~offers).any(1),accept=offers[rid,action],hit=~open_[rid,action])


def run(key):
    assert key=="positive" or key in SOURCES
    source=BANK/"traces.json" if key=="positive" else ACTORS/key/"result.json"
    dest=OUT/key
    course.register(dest/"registration.json",dict(code=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),source=digest(source),
        design="Only recorded actions on training maps. First occurrence of each distinct BlindView. An offer is an adjacent service tile reachable using a legal physical move from the visible 3x3. Choice additionally requires at least one other destination without service. Center and departure status recorded separately. No action advice."))
    tasks={x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    if key=="positive":
        tapes=read(source)
    else:
        lookup={}
        for filename,sha in read(source)["files"].items():
            f=source.parent/filename
            assert digest(f)==sha
            for z in read(f):lookup[z["name"]]=z
        tapes={tid:lookup[x["name"]] for tid,x in tasks.items()}
    assert len(tapes)==(655 if key=="positive" else 960)
    stats=Counter()
    details={}
    for tid,t in tapes.items():
        row=tasks[tid]
        assert "train" in row["name"] and row["name"]==t["name"]
        data=describe(row,t)
        details[tid]=data
        stats.update(maps=1,won=t["success"],visible=len(data),center=sum(v["center"] for v in data.values()))
        choices=[v for v in data.values() if v["choice"] and not v["center"]]
        stats.update(choice=len(choices),take=sum(v["accept"] for v in choices))
        if choices:
            item=choices[0]
            stats.update(eligible=1,first_take=int(item["accept"]),eligible_success=t["success"],
                before_first=int(item["before"]),take_and_success=int(item["accept"] and t["success"]))
    course.register(dest/"result.json",dict(registration=digest(dest/"registration.json"),stats=stats,details=details))
    print(key,dict(stats),flush=True)


if __name__=="__main__":
    for key in sys.argv[1:]:run(key)
