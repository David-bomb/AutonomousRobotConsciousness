"""Перенос проверенных решений на обязательных сервисных объездах и парных контролях."""
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from archive_achieved_peak import PARENT
import elite_initializer as original
from frontier_data import FOLDER
import night
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read
from service_avoidance_audit import OUT as AUDIT
from service_decision_prefixes import OUT as FORKS
import shared_prefix_training as pref

OUT=HERE/"service-decision-student"
ARMS=("retain","hard","control","both")


def register():
    assert read(FORKS/"result.json")["eligible"]
    spec=dict(code=digest(Path(__file__)),forks=digest(FORKS/"result.json"),paired_objective=digest(HERE/"shared_prefix_training.py"),
              donor=digest(PARENT/"weights.pt"),seed=SEED,device="cuda",prep=pref.STEPS,online=pref.ONLINE,
              design="Same 48 native successes, 24 ordinary online34 anchors, 12 hard and 12 control physical decision pairs per batch. For each adjacent native prefix where the complete frozen greedy suffix changes from failure to success or vice versa, target the action with the successful rollout. Positive target margin is the observed absolute difference of native terminal returns. Retain the donor-relative action gap on both sets, train margins on only mandatory detours, only matched controls, or both. Same tensors, one mean objective, same T=.25 and fresh Adam .0001. No service class or map identifier enters Navigator. Report held native40 separately from its four no-safe-shortest tasks. Nominate each student by native40/d32/d16/earlier budget, then transfer each to the same full online GRPO, four budgets and a single greedy native dev policy.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def prepare_cases():
    result=read(FORKS/"result.json")
    cases=[]
    counts=Counter()
    for kind in ("hard","control"):
        for tid,sha in sorted(result["outcomes"][kind]["cases"].items()):
            f=FORKS/"cases"/(tid+".json")
            assert digest(f)==sha
            d=read(f)
            for c in d["changes"]:
                j=c["step"]
                left,right=d["rides"][j:j+2]
                ua,ub=left["actual_return"],right["actual_return"]
                assert (ub>ua)==bool(c["win_after"]) and (ua==0)!=(ub==0)
                winner,loser=(right,left) if ub>ua else (left,right)
                assert winner["commands"][:j]==loser["commands"][:j] and winner["commands"][j]!=loser["commands"][j]
                cases.append(dict(task=tid,kind=kind,prefix=winner["commands"][:j],best=int(winner["commands"][j]),
                                  worst=int(loser["commands"][j]),fit_delta=abs(ua-ub),step=j))
                counts[kind]+=1
    course.register(OUT/"result.json",dict(source=digest(FORKS/"result.json"),counts=counts,cases=cases))


def load():
    with patch.object(pref,"OUT",OUT): data,table,opts,cases=pref.load()
    rows={r["task_id"]:r["family"] for r in read(FOLDER/"train.json")["native"]}
    by={k:defaultdict(lambda:defaultdict(list)) for k in ("hard","control")}
    for i,c in enumerate(cases): by[c["kind"]][rows[c["task"]]][c["task"]].append(i)
    buckets=tuple([[v[t] for t in sorted(v)] for _,v in sorted(by[k].items())] for k in ("hard","control"))
    mask=torch.tensor([c["kind"]=="hard" for c in cases])
    d=table[-1]
    deltas={"retain":torch.zeros_like(d),"hard":d*mask,"control":d*~mask,"both":d}
    return data,table[:-1],deltas,opts[:-1]+buckets,cases


def sample(rng,opts,unused):
    nf,nb,nw,width,anchors,hard,control=opts
    ids=pref.ordinary.base_draw(rng,nf,nb)
    i=48
    for offset,buckets,n in ((nw,anchors,24),(width,hard,12),(width,control,12)):
        for f in rng.integers(len(buckets),size=n):
            parents=buckets[f]
            cases=parents[rng.integers(len(parents))]
            ids[i]=offset+cases[rng.integers(len(cases))]
            i+=1
    return ids


def check():
    torch.set_num_threads(1)
    spec=register()
    prepare_cases()
    data,table,deltas,opts,cases=load()
    assert torch.equal(deltas["both"],deltas["hard"]+deltas["control"]) and torch.all(deltas["hard"]*deltas["control"]==0)
    assert torch.all(deltas["both"]>=.849999) and not torch.any(deltas["retain"])
    rng=np.random.default_rng(SEED)
    for _ in range(250):
        x=sample(rng,opts,None)
        assert np.all(x[:48]<opts[2]) and np.all((x[48:72]>=opts[2])&(x[48:72]<opts[3]))
        assert all(cases[i-opts[3]]["kind"]=="hard" for i in x[72:84])
        assert all(cases[i-opts[3]]["kind"]=="control" for i in x[84:])
        assert np.all(data["action"][x[72:]]==len(table[0])+x[72:]-opts[3])
    course.register(OUT/"check.json",dict(code=spec["code"],cases=len(cases),physical=digest(FORKS/"result.json"),
                    batches=250,paired_gradient=digest(pref.OUT/"training-check.json")))
    print("Service decisions for the same matched inputs",len(cases),flush=True)


def hard_score(records,split):
    labels=read(AUDIT/"result.json")["maps"][split]
    ids={k for k,v in labels.items() if v["classification"]=="no_safe_geodesic"}
    rows=[r for r in records if r["name"] in ids]
    assert set(r["name"] for r in rows)==ids
    return dict(n=len(ids),wins=sum(r["success"] for r in rows))


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert torch.cuda.is_available() and spec["code"]==read(OUT/"check.json")["code"]
    torch.set_num_threads(1)
    data,base,deltas,opts,_=load()
    base=tuple(v.cuda() for v in base)
    held=read(FOLDER/"probe.json")
    points=[]
    for b in pref.STEPS:
        for a in ARMS:
            dest=OUT/a
            course.register(dest/"registration.json",dict(common=digest(OUT/"training-registration.json"),arm=a))
            table=base+(deltas[a].cuda(),)
            def loss(q,ids,w): return pref.objective(q,ids,w,table,True)
            with patch.object(original,"OUT",dest),patch.object(original,"PARENT",PARENT),patch.object(original,"draw",sample),patch.object(original,"objective",loss):
                r=original.train("warm",b,data,opts,None,held)
            folder=dest/"models/warm"/str(b)
            points.append(dict(arm=a,step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],
                               hard_held=hard_score(read(folder/"frontier-probe/native/rides.json"),"held"),
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data,base,table,deltas
    nominees={a:max((r for r in points if r["arm"]==a),key=lambda r:(r["native"],r["d32"],r["d16"],-r["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    results={}
    for a,r in nominees.items():
        origin="service-prefix-"+a
        out=transfer(origin,OUT/a/"models/warm"/str(r["step"]),pref.ONLINE)
        for p in out:
            cfg=dict(method="grpo",group=4,origin=origin,course="elite-transfer",seed=SEED)
            p["hard_dev"]=hard_score(read(HERE/"runs"/night.key(cfg)/str(p["budget"])/"dev/rides.json"),"dev")
        results[a]=out
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
