"""После заезда измерить доступность нужной станции и достижение окна. Только исходные учебные карты."""
from collections import Counter,defaultdict
from pathlib import Path
from service_cycle44 import LEADER,RUNS
from service_diagonal_data import OUT as BANK
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import MOVES
from maze.grid import destination

OUT=HERE/"missed44"

def describe(row,rec):
    env=course.CourseRide(row)
    states=set()
    obs=[]
    for j,c in enumerate(rec["commands"]):
        v=env.view()
        if v in states:break
        states.add(v)
        accept=False
        visible=set()
        taken=None
        for i,m in enumerate(MOVES):
            z=destination(v.window,(1,1),m)
            if z is None:continue
            s=v.window[z[1]][z[0]]
            if s in "FR":
                visible.add(s)
                if i==int(c):taken=s
        obs.append(dict(position=v.position,action=int(c),offered=sorted(visible),taken=taken,
                        window="".join(v.window),distances=(v.fuel_distance,v.repair_distance)))
        assert env.step(int(c))[1]==(j+1==len(rec["commands"]))
    else:assert env.record()==rec
    return obs

def main():
    source=RUNS/"leader/result.json"
    assert read(RUNS/"leader/registration.json")["actor"]==digest(LEADER/"weights.pt")
    course.register(OUT/"registration.json",dict(actor=digest(LEADER/"weights.pt"),source=digest(source),
        positive=digest(BANK/"traces.json"),driver=digest(Path(__file__)),train=digest(FOLDER/"train.json"),
        design="After training episodes, separately count whether the station type corresponding to terminal failure was actually adjacent, accepted or never in sight before a repeated view. Find earliest divergence from existing successful own train tapes. Only adjacent cells and factual current-position distances. No labels from full maps, no inference shortcuts."))
    original={}
    for file,h in read(source)["files"].items():
        f=source.parent/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    traces=read(BANK/"traces.json")
    details={}
    counts=defaultdict(Counter)
    for row in read(FOLDER/"train.json")["native"]:
        tid=row["task_id"]
        t=original[row["name"]]
        assert "train" in row["name"]
        need={"BROKEN":"R","EMPTY":"F"}.get(t["status"])
        obs=describe(row,t)
        z=dict(status=t["status"],events=len(obs),cycle=len(obs)<t["steps"],positive=tid in traces)
        if need:
            idx=0 if need=="F" else 1
            near=[i for i,v in enumerate(obs) if need in v["offered"]]
            entered=[i for i,v in enumerate(obs) if need==v["taken"]]
            dists=[v["distances"][idx] for v in obs if v["distances"][idx] is not None]
            dist=min(dists,default=None)
            z.update(adjacent=bool(near),entered=bool(entered),seen=any(need in v["window"] for v in obs),
                     missed=bool(near) and not entered,min_distance=dist)
        if not t["success"] and tid in traces:
            good=traces[tid]
            assert good["success"] and good["name"]==t["name"]
            j=next(i for i,(a,b) in enumerate(zip(t["commands"],good["commands"])) if a!=b)
            if j<len(obs):
                v=obs[j]
                z.update(first=j,early=j<=2,station=any(s in "FR" for s in v["window"]),offered=bool(v["offered"]),
                         action=int(good["commands"][j]),original=v["action"])
                if need:
                    z.update(seen_needed=need in v["window"],offered_needed=need in v["offered"])
        for k in (t["status"],"win" if t["success"] else "loss"):
            counts[k].update(n=1)
            counts[k].update({a:int(b) for a,b in z.items() if isinstance(b,bool)})
            if need and z["min_distance"] is not None:counts[k].update(within2=z["min_distance"]<=2,within4=z["min_distance"]<=4)
            if "first" in z:counts[k].update(divergence=1)
        details[tid]=z
    assert len(details)==960
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,details=details))
    print({k:dict(v) for k,v in counts.items()},flush=True)

if __name__=="__main__":main()
