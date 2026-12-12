"""Какие два хода действительно можно было выполнить на исходной и узкой карте."""
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import median
from frontier_data import FOLDER
from observed_side_passages import levels
from protocol import HERE,course,digest,read
from side_passage_native_decisions import OUT as BANK, inventory

OUT=HERE/"side-passage-action-geometry"


def outcome(env,action,prior):
    s=deepcopy(env)
    before=s.env.position
    _,end=s.step(action)
    p=s.env.position
    g=s.env.level.goal
    dist=lambda xy:max(abs(g[0]-xy[0]),abs(g[1]-xy[1]))
    return dict(moved=before!=p,xy=p,terminal=end,goal_delta=dist(p)-dist(before),visited=p in prior,
                service=before!=p and s.env.level.grid[p[1]][p[0]] in "FR")


def main():
    d=read(BANK/"result.json")
    spec=dict(code=digest(Path(__file__)),bank=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),
              design="For every one of the 70 helpful and 12 protective true one-command training pairs, restore the "
              "same prefix in the original and the tight map. Execute BOTH the native policy's choice and the tight "
              "policy's choice once in each simulator from its own full copied state. Record actual legal motion, "
              "public geometric displacement relative to the known B using Chebyshev distance, revisits, actual "
              "service entry, and which local cells and service distances differ. Investigate whether a newly "
              "available physical exit leads directly toward B. This is descriptive only and never supplies labels.")
    course.register(OUT/"registration.json",spec)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    wit=inventory()
    cases={}
    stats=defaultdict(Counter)
    steps=defaultdict(list)
    for tid,sha in d["cases"].items():
        if (HERE/"verified-target.json").exists():
            return
        f=BANK/"cases"/(tid+".json")
        assert digest(f)==sha
        raw=read(f)
        if raw["collision"] or raw["counterfactual"] is None:
            continue
        standard,sub=raw["original"],raw["counterfactual"]
        if standard["success"]==sub["success"]:
            continue
        row=tasks[tid]
        slim=levels(row,wit[tid])["tight"]["row"]
        s,t=course.CourseRide(row),course.CourseRide(slim)
        i=raw["step"]
        visited={s.env.position}
        for cmd in standard["commands"][:i]:
            assert not s.step(int(cmd))[1] and not t.step(int(cmd))[1]
            assert s.env.position==t.env.position
            visited.add(s.env.position)
        a,b=int(standard["commands"][i]),int(sub["commands"][i])
        assert a!=b and raw["narrow"]["commands"][i]==str(b)
        table={label:{name:outcome(env,action,visited) for name,action in (("native",a),("tight",b))}
               for label,env in (("native",s),("tight",t))}
        view,v2=s.view(),t.view()
        win=table["native"]["tight" if sub["success"] else "native"]
        loss=table["native"]["native" if sub["success"] else "tight"]
        diff=sum(x!=y for p,q in zip(view.window,v2.window,strict=True) for x,y in zip(p,q,strict=True))
        flags=dict(newly_open=table["native"]["native"]["moved"] and not table["tight"]["native"]["moved"],
                   both_available_in_tight=table["tight"]["native"]["moved"] and table["tight"]["tight"]["moved"],
                   both_available_in_native=table["native"]["native"]["moved"] and table["native"]["tight"]["moved"],
                   losing_action_closer=loss["goal_delta"]<win["goal_delta"],winning_action_closer=win["goal_delta"]<loss["goal_delta"],
                   winning_action_away=win["goal_delta"]>0,winning_revisit=win["visited"],losing_revisit=loss["visited"],
                   winning_service=win["service"],losing_service=loss["service"],losing_bump=not loss["moved"],
                   changed_window=diff>0,changed_services=(view.fuel_distance,view.repair_distance)!=(v2.fuel_distance,v2.repair_distance))
        lab="helpful" if sub["success"] else "protective"
        cases[tid]=dict(family=row["family"],label=lab,step=i+1,xy=s.env.position,changed_neighborhood_cells=diff,table=table,flags=flags)
        stats[lab].update(n=1,**flags)
        steps[lab].append(i+1)
    assert stats["helpful"]["n"]==70 and stats["protective"]["n"]==12
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=stats,cases=cases,
                    median_command={k:median(v) for k,v in steps.items()}))
    print("Physical decisions on original vs narrower layout",{k:dict(v) for k,v in stats.items()},flush=True)


if __name__=="__main__":
    main()
