"""Локализовать одиночные решения в фактических учебных объездах к станциям."""
from collections import Counter, defaultdict
from pathlib import Path
import torch

from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from maze.grid import wave
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from refresh_native_inventory import OUT as BANK
from service_avoidance_audit import OUT as AUDIT
from teacher_fork_probe import choose_many

OUT=HERE/"service-decision-prefixes"


def prefix_states(row,route):
    env=course.CourseRide(row)
    grid=tuple(row["grid"])
    start,goal=(course.locate(grid,c) for c in "AB")
    da={p:d for p,d,_ in wave(grid,[start])}
    db={p:d for p,d,_ in wave(grid,[goal])}
    states=[]
    first=None
    for j,c in enumerate(route["commands"]):
        pos=env.env.position
        assert env.step(int(c))[1]==(j+1==route["steps"])
        nxt=env.env.position
        off=da[nxt]+db[nxt]>db[start]
        tile=grid[nxt[1]][nxt[0]]
        service=nxt!=pos and tile in "FR"
        if first is None and service and off: first=j
        states.append(dict(off_corridor=off,leaves_corridor=off and da[pos]+db[pos]==db[start],service=service,
                           enters_off_service=service and off,away=db[nxt]>db[pos],tile=tile,position=pos))
    assert env.record()==route
    return states,first


@torch.inference_mode()
def trace(net,row,route):
    actions=route["commands"]
    states,first=prefix_states(row,route)
    cache={}
    results=[]
    for base in range(0,len(actions),32):
        envs=[]
        for j in range(base,min(base+32,len(actions))):
            e=course.CourseRide(row)
            for c in actions[:j]: assert not e.step(int(c))[1]
            envs.append(e)
        active=list(range(len(envs)))
        while active:
            views=[envs[i].view() for i in active]
            choose_many(net,views,cache)
            active=[i for i,v in zip(active,views,strict=True) if not envs[i].step(cache[v])[1]]
        results.extend(e.record() for e in envs)
    results.append(route)
    changes=[]
    for j,(r,s) in enumerate(zip(results[:-1],results[1:],strict=True)):
        assert r["commands"][:j]==actions[:j] and s["commands"][:j+1]==actions[:j+1]
        if r["success"]==s["success"]: continue
        assert r["commands"][j]!=actions[j]
        changes.append(dict(step=j,win_after=s["success"],archive=int(actions[j]),greedy=int(r["commands"][j]),**states[j]))
    return dict(first_off_service=first,changes=changes,rides=results)


def main():
    torch.set_num_threads(1)
    inv=read(BANK/"result.json")
    actual=read(AUDIT/"result.json")["maps"]["train"]
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    hard=sorted(t for t in inv["best"] if actual[tasks[t]["name"]]["classification"]=="no_safe_geodesic")
    safe={t for t in inv["best"] if actual[tasks[t]["name"]]["classification"] in ("all_safe_service_required","some_geodesics_unsafe")}
    pairs={}
    for tid in hard:
        rec=inv["best"][tid]["record"]
        options=[t for t in safe if tasks[t]["family"]==tasks[tid]["family"]]
        other=min(options,key=lambda t:(actual[tasks[t]["name"]]["classification"]!="all_safe_service_required",
                                       abs(inv["best"][t]["record"]["steps"]-rec["steps"]),t))
        safe.remove(other)
        pairs[tid]=other
    assert len(pairs)==len(set(pairs.values()))==31
    spec=dict(code=digest(Path(__file__)),inventory=digest(BANK/"result.json"),service=digest(AUDIT/"result.json"),
              weight=digest(PARENT/"weights.pt"),pairs=pairs,
              matching_attempt=digest(OUT/"initial-matching.py"),matching="First attempt had seven hard baffle parents and only six eligible distinct all-safe baffle controls. No model or diagnostic rides were run. Keep same-family matching without replacement, allowing a service-required control with at least one physically safe shortest route when all-safe controls run out; use closest archived tape length within class.",
              design="For all 31 archived native successes on tasks with no physically safe geometric shortest route, plus 31 distinct same-family service-required controls with a safe geometric shortest route, replay every exact successful prefix. From each restored native simulator state use frozen greedy online34 until natural termination. A transition from failure at prefix t to success at t+1 isolates one witnessed action that rescues the same state with the identical greedy continuation. Record opposite transitions, all outcomes and physical action strings. The last all-archive trip is a finish by construction and is disclosed. Descriptive training-only study. Record how many such choices enter a service, depart a shortest corridor, or precede the first service outside it. Open a matched single-policy training test if >=20 distinct rescuable decisions occur on >=12 of the hard native parents within >=4 families.")
    course.register(OUT/"registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    labels=read(HERE/"achieved34-train/result.json")["labels"]
    result={}
    for kind,ids in (("hard",hard),("control",list(pairs.values()))):
        counts=Counter()
        maps=set()
        fam=set()
        contexts=set()
        files={}
        for tid in ids:
            if (HERE/"verified-target.json").exists(): return
            row=tasks[tid]
            route=inv["best"][tid]["record"]
            f=OUT/"cases"/(tid+".json")
            if not f.exists(): course.register(f,dict(task=tid,**trace(net,row,route)))
            d=read(f)
            assert d["task"]==tid and len(d["rides"])==route["steps"]+1
            raw=HERE/"achieved34-train/cases"/(tid+".json")
            assert digest(raw)==labels[tid]["tape"] and d["rides"][0]==read(raw)["greedy"] and d["rides"][-1]==route
            counts.update(maps=1,initial_wins=d["rides"][0]["success"],prefixes=len(d["rides"]),
                          completed_native_commands=sum(r["steps"] for r in d["rides"]),
                          archive_prefix_commands=sum(range(route["steps"]+1)))
            files[tid]=digest(f)
            e=course.CourseRide(row)
            at={c["step"]:c for c in d["changes"]}
            for j,a in enumerate(route["commands"]):
                if j in at:
                    c=at[j]
                    if c["win_after"]:
                        contexts.add((tid,e.view()))
                        maps.add(tid)
                        fam.add(row["family"])
                        counts.update(rescues=1,enters_service=c["service"],enters_off_service=c["enters_off_service"],
                                      leaves_corridor=c["leaves_corridor"],away=c["away"],
                                      before_first_off_service=d["first_off_service"] is not None and j<d["first_off_service"])
                    else: counts["lost"]+=1
                assert e.step(int(a))[1]==(j+1==route["steps"])
        result[kind]=dict(counts=counts,parents=len(maps),families=sorted(fam),unique_contexts=len(contexts),cases=files)
        print("Service prefix decisions",kind,dict(counts),len(contexts),len(maps),len(fam),flush=True)
    h=result["hard"]
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),outcomes=result,
                    eligible=h["unique_contexts"]>=20 and h["parents"]>=12 and len(h["families"])>=4))


if __name__=="__main__": main()
