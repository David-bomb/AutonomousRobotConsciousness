"""Recompute E59 geometry metrics and four-way selection from primary map-level totals."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
from repeat_causal import ROOT, load, lines, save, sha

EXP=ROOT/"results/E-0059"
r=EXP/"runs"
split=load(r/"M-LOCK/split.json")
assert all(len(p)==len(set(p)) for p in split.values())
assert len(set(sum(split.values(),[])))==sum(map(len,split.values()))
def metrics(path,part):
    by=defaultdict(list)
    for row in lines(path):by[row["mode"]].append(row)
    result={}
    for mode,group in by.items():
        assert sorted(row["index"] for row in group)==sorted(split[part]) and all(row["examples"]==2 for row in group)
        sels=[x for x in group if x["firsts"]]
        result[mode]=dict(maps=len(group),
            accuracy=sum(x["hits"] for x in group)/sum(x["firsts"] for x in group),
            mae=sum(x["mae_sum"] for x in group)/sum(x["pairs"] for x in group),
            intersite=sum(x["intersite_sum"] for x in group)/sum(x["intersite_pairs"] for x in group),
            sensor=sum(x.get("sensor_sum",0) for x in group)/max(1,sum(x.get("sensors",0) for x in group)),
            map_average_accuracy=mean(x["hits"]/x["firsts"] for x in sels),map_average_mae=mean(x["mae_sum"]/x["pairs"] for x in group))
    return result
tune={u:metrics(r/"M01t"/f"tune-{u:04}-maps.jsonl","tune")["learned"] for u in (600,1200,1800,2400)}
u=max(tune,key=lambda u:(tune[u]["accuracy"],-tune[u]["mae"],-u))
assert u==load(r/"M01t/selection.json")["update"]
assert sha(r/"M01t/frozen.pt")==sha(r/"M01t"/f"cost-{u:04}.pt")
held=metrics(r/"M02/held-maps.jsonl","held")
base=held["initial"]
delta={tag:dict(accuracy_in_percentage_points=(m["accuracy"]-base["accuracy"])*100,
                    relative_mae_reduction=(1-m["mae"]/base["mae"])*100) for tag,m in held.items()}
for tag,expect in load(r/"M02/held.json").items():
    for k in ("accuracy","mae"):
        assert abs(held[tag][k]-expect[k])<1e-10
report=dict(selected=u,weights=sha(r/"M01t/frozen.pt"),tune=tune,held=held,delta=delta,
            split_sha=sha(r/"M-LOCK/split.json"),primary_sha=sha(r/"M02/held-maps.jsonl"),script=sha(Path(__file__)))
save(EXP/"evaluation/m02-independent.json",report)
print(u,delta)
