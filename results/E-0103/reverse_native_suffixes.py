"""После разной длины общей учебной поездки передать управление замороженной сети."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import torch

from protocol import HERE, course, digest, read
from reverse_native_behavior import OUT as FREE, source, exp
from reverse_native_commands import extract
from rollout_values import visit
from train_policy_drift import network
from frontier_data import FOLDER

OUT=HERE/"reverse-native-suffixes"
CUTS=(0,1,4,8,-32,-16,-8,-4,-1)


def inspect(actor,row,targets,free):
    sim=course.CourseRide(row)
    trace="".join(map(str,targets.tolist()))
    index={str(k):k if k>=0 else len(trace)+k for k in CUTS if -len(trace)<=k<len(trace)}
    states={}
    for i,c in enumerate(trace):
        if i in index.values():states[i]=deepcopy(sim)
        assert sim.step(int(c))[1]==(i+1==len(trace))
    assert sim.record()["success"]
    live=states.copy()
    cache={}
    while live:
        views=[e.view() for e in live.values()]
        visit(actor,cache,views)
        live={t:e for (t,e),v in zip(live.items(),views,strict=True) if not e.step(cache[v][0])[1]}
    actual={str(i):env.record()for i,env in states.items()}
    for i in states:assert actual[str(i)]["commands"].startswith(trace[:i])
    assert actual["0"]==free
    return dict(task=row["task_id"],reference=trace,index=index,trials=actual)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    cfg=read(exp.OUT/"training-registration.json")
    assert cfg["new"]==digest(exp.OUT/"data.json")
    meta=read(exp.OUT/"data.json")
    spec=dict(code=digest(Path(__file__)),bank=cfg["new"],tapes=digest(FREE/"result.json"),cuts=CUTS,
              extractor=digest(HERE/"reverse_native_commands.py"),forward=digest(HERE/"rollout_values.py"),
              train=digest(FOLDER/"train.json"),design="Actual A, fixed training prefix, then greedy. Only 41 "
              "inverse-only acquisitions. Distinct cuts evaluated once per parent. Zero cut must reproduce free tape.")
    course.register(OUT/"registration.json",spec)
    records=extract(meta)
    tasks={t["task_id"]:t for t in read(FOLDER/"train.json")["native"]}
    all_results={}
    for arm in exp.ARMS:
        w=source(arm)/"models/warm/8192/weights.pt"
        old=read(FREE/"result.json")["scores"][arm+"-8192"]
        path=FREE/(arm+"-8192")/"inverse.json"
        assert old["weights"]==digest(w) and old["inverse"]["tape"]==digest(path)
        actor=network(w)
        result={str(k):Counter() for k in CUTS}
        cost=Counter()
        files={}
        for tid,free in zip(meta["inverse"],read(path),strict=True):
            if (HERE/"verified-target.json").exists():return
            row=tasks[tid]
            assert "train" in row["name"] and row["name"]==free["name"]
            dest=OUT/arm/(tid+".json")
            if not dest.exists():course.register(dest,inspect(actor,row,records[tid][1],free))
            x=read(dest)
            files[tid]=digest(dest)
            cost.update(prefix=len(x["reference"]),unique_trials=len(x["trials"]),
                        actual=sum(t["steps"]-int(i)for i,t in x["trials"].items()))
            for k,t in x["index"].items():
                rec=x["trials"][str(t)]
                result[k].update(n=1,wins=rec["success"],first_match=rec["commands"][t]==x["reference"][t],
                                 commands=rec["steps"]-t)
        all_results[arm]=dict(weights=digest(w),cost=cost,results=result,files=files)
        print(arm,[(k,c["n"],c["wins"],c["first_match"])for k,c in result.items()],dict(cost),flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),arms=all_results))


if __name__=="__main__":
    main()
