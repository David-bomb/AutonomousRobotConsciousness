"""Перерасход команд при общем пороге для парных опытов с нулевым градиентом."""
from pathlib import Path
import json
from itertools import accumulate
from collections import Counter
from math import ceil
from protocol import HERE,course,digest,read

OUT=HERE/"flat-adam-pairs"


def point(path,b,skip):
    p=path/str(b)
    s=read(p/"summary.json")
    with (path/"groups.jsonl").open(encoding="utf-8") as f:groups=[json.loads(next(f))for _ in range(s["groups"])]
    totals=Counter()
    for i,g in enumerate(groups,1):
        assert g["group"]==i and g["accepted"] and len(g["rides"])==s["config"]["group"]
        steps=sum(t["steps"] for t in g["rides"])
        assert totals["commands"]<b
        totals.update(commands=steps,updates=2*ceil(len(g["rides"])/4 if s["config"]["method"]=="gspo" else steps/48))
        assert totals["commands"]==g["commands"]
    assert s["commands"]==totals["commands"]>=b and s["updates"]==groups[-1]["updates"]
    omitted=totals["updates"]-s["updates"]
    if skip:assert read(p/"flat-step-counts.json")["omitted"]==omitted
    else:assert omitted==0
    return groups,dict(folder=p.relative_to(HERE).as_posix(),summary=digest(p/"summary.json"),
                       dev=s["dev"],stage=s["stage"],groups=len(groups),updates=s["updates"],omitted=omitted,
                       commands=totals["commands"],overshoot=totals["commands"]-b,final=profile(groups[-1]))


def profile(g):
    v=g["rides"]
    assert len({z["name"]for z in v})==1
    return dict(name=v[0]["name"],task=g["task"],group=g["group"],commands=sum(z["steps"]for z in v),
                wins=g["wins"],max_steps=max(z["steps"]for z in v),failure=Counter(z["status"]for z in v),
                limit_steps=sum(z["steps"]for z in v if z["status"]=="LIMIT"),refuels=sum(z["refuels"]for z in v),
                repairs=sum(z["repairs"]for z in v),bumps=sum(z["bumps"]for z in v))


def main():
    spec=read(HERE/"flat-adam/registration.json")
    reg=dict(code=digest(Path(__file__)),source=digest(HERE/"flat-adam/registration.json"),budget=spec["short"],
             design="Only the archived prefix at the short budget. Compare tasks, actions, update counts, "
                    "terminal groups and the longest group of each arm. Do not truncate any ride.")
    course.register(OUT/"registration.json",reg)
    points={}
    for g,m in spec["cells"]:
        key=f"{m}-g{g}"
        a,b=[point(HERE/"runs"/f"{key}-family34-matched{suffix}-s95002-leader-native-frontier",spec["short"],bool(suffix)) for suffix in ("","-flat-skip")]
        z=list(zip(a[0],b[0]))
        first=lambda k: next((i for i,(x,y)in enumerate(z,1) if x[k]!=y[k]),None)
        common=sum(x["task"]==y["task"]for x,y in z)
        def longest(u):
            return max(range(len(u)),key=lambda i:sum(p["steps"]for p in u[i]["rides"]))
        lc,ls=longest(a[0]),longest(b[0])
        longest_pairs=[]
        for i in sorted({lc,ls}):
            longest_pairs.append([profile(q[0][i])if i<len(q[0])else None for q in (a,b)])
        points[key]=dict(default=a[1],skip=b[1],first_different={k:first(k)for k in ("task","rides","updates")},
                         same_task=common,n=len(z),longest_pairs=longest_pairs)
        print(key,common,len(z),first("task"),first("rides"),first("updates"),
              [(p[1]["final"]["commands"],p[1]["final"]["limit_steps"])for p in (a,b)],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),points=points))


if __name__=="__main__":main()
