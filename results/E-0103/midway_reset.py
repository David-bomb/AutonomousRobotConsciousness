"""В одной точке учебного маршрута сравнить продолжение и новую сессию."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import torch

from early_family39 import LEADER
from frontier_data import FOLDER,shape
from protocol import HERE,course,digest,identity,read
from teacher_fork_probe import choose_many
from train_policy_drift import network
from maze.grid import wave

SOURCE=HERE/"remaining-loops/result.json"
OUT=HERE/"midway-reset"
BANDS={"short":(8,15),"long":(24,31)}


def moved(row,p,dist):
    a=course.locate(row["grid"],"A")
    x,y=p
    grid=[list(s)for s in row["grid"]]
    assert grid[y][x]=="."
    grid[a[1]][a[0]]="."
    grid[y][x]="A"
    new=dict(row,name=f"{row['name']}-reset-{x}-{y}",parent=row["name"],grid=["".join(s)for s in grid],
             shortest=dist[p])
    assert shape(new["grid"])==row["geometry"]
    new["task_id"]=identity(new)
    assert new["task_id"]!=row["task_id"]
    return new


def prepare(row,ref):
    assert ref["name"]==row["name"] and ref["success"] and "train" in row["name"]
    src=course.CourseRide(row)
    trace=ref["commands"]
    grid=row["grid"]
    goal=course.locate(grid,"B")
    dist={p:d for p,d,_ in wave(tuple(grid),[goal])}
    pick={}
    for i,c in enumerate(trace):
        x,y=src.env.position
        if grid[y][x]==".":
            for label,(lo,hi)in BANDS.items():
                if lo<=len(trace)-i<=hi:
                    pick[label]=(i,(x,y))
        assert src.step(int(c))[1]==(i==len(trace)-1)
    assert src.record()==ref
    result={}
    sessions={}
    for label in BANDS:
        if label not in pick:
            result[label]=dict(reason="no_floor")
            continue
        i,p=pick[label]
        v=moved(row,p,dist)
        reset=course.CourseRide(v)
        rec=dict(t=i,position=p,remaining=len(trace)-i,action=int(trace[i]),task=v["task_id"])
        if reset.shortest is None:
            result[label]=dict(rec,reason="unreachable")
            continue
        trial=deepcopy(reset)
        for c in trace[i:]:
            if trial.step(int(c))[1]: break
        if not trial.record()["success"]:
            result[label]=dict(rec,reason="failed_replay",replay=trial.record())
            continue
        assert trial.record()["commands"]==trace[i:]
        original=course.CourseRide(row)
        for c in trace[:i]:assert not original.step(int(c))[1]
        a,b=original.view(),reset.view()
        assert a.position==b.position==p and a.dx==b.dx and a.dy==b.dy
        assert (a.fuel_distance,a.repair_distance)==(b.fuel_distance,b.repair_distance)
        assert b.last_move is None and a.last_move is not None
        result[label]=dict(rec,reason="pair",replay=trial.record(),changed_memory=a.memory!=b.memory)
        sessions[label,"continue"]=original
        sessions[label,"reset"]=reset
    return result,sessions


def score(info):
    agg=Counter(maps=1)
    agg[info["reason"]]+=1
    if "replay" in info:agg["replay_steps"]+=info["replay"]["steps"]
    if info["reason"]!="pair":return agg
    a,b=info["continue"],info["reset"]
    i=info["t"]
    picked=a["commands"][i]
    fresh=b["commands"][0]
    hit=str(info["action"])
    agg.update(old_steps=a["steps"]-i,new_steps=b["steps"],prefix=i,old_wins=a["success"],new_wins=b["success"],
               lost=a["success"] and not b["success"],gained=b["success"] and not a["success"],
               old_match=picked==hit,new_match=fresh==hit,same=picked==fresh,memory=info["changed_memory"],
               old_return=a["actual_return"],new_return=b["actual_return"])
    return agg


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=network(LEADER/"weights.pt")
    meta=read(FOLDER/"check.json")
    assert meta["train"]==digest(FOLDER/"train.json") and meta["probe"]==digest(FOLDER/"probe.json")
    native={t["task_id"]:t for t in read(FOLDER/"train.json")["native"]}
    tasks=read(SOURCE)["maps"]
    assert len(tasks)==725 and tasks.keys()<=native.keys()
    held={t["geometry"]for t in read(FOLDER/"probe.json")["native"]}
    assert held.isdisjoint({t["geometry"]for t in native.values()})
    spec=dict(code=digest(Path(__file__)),actor=digest(LEADER/"weights.pt"),source=digest(SOURCE),
              train=meta["train"],split=digest(FOLDER/"check.json"),bands=BANDS,seed=None,
              design="For each verified training tape use the last non-service floor within each range, no substitutions after a failure. Confirm original and reset reach B with the same commands. Then run one greedy suffix per context. Reset changes initial position, memory, previous action, remaining stock and clock. A comparison is eligible for training follow-up if long n>=250 and either reference action agreement drops >=8pp or success drops >=5pp.")
    course.register(OUT/"registration.json",spec)
    stats={k:Counter()for k in BANDS}
    cases={}
    ids=sorted(tasks)
    for start in range(0,len(ids),12):
        if (HERE/"verified-target.json").exists():return
        file=OUT/"groups"/f"{start:04d}.json"
        chunk=ids[start:start+12]
        if not file.exists():
            all_envs={}
            details={}
            for tid in chunk:
                info,envs=prepare(native[tid],tasks[tid]["verified"])
                details[tid]=info
                for (band,k),e in envs.items():all_envs[tid,band,k]=e
            active=list(all_envs)
            cache={}
            while active:
                views=[all_envs[key].view()for key in active]
                choose_many(actor,views,cache)
                active=[k for k,v in zip(active,views,strict=True) if not all_envs[k].step(cache[v])[1]]
            for (tid,band,k),env in all_envs.items():
                rec=env.record()
                i=details[tid][band]["t"]
                if k=="continue":assert rec["commands"].startswith(tasks[tid]["verified"]["commands"][:i])
                details[tid][band][k]=rec
            course.register(file,details)
        stored=read(file)
        assert set(stored)==set(chunk)
        cases[file.name]=digest(file)
        for tid,entries in stored.items():
            for label,info in entries.items():stats[label].update(score(info))
    l=stats["long"]
    ok=l["pair"]>=250 and ((l["old_match"]-l["new_match"])*100>=8*l["pair"] or
                           (l["old_wins"]-l["new_wins"])*100>=5*l["pair"])
    result=dict(registration=digest(OUT/"registration.json"),profiles=stats,eligible=ok,files=cases,
                original_check_commands=sum(v["verified"]["steps"] for v in tasks.values()))
    course.register(OUT/"result.json",result)
    print(stats,ok,flush=True)


if __name__=="__main__":main()
