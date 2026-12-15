"""На одинаковых физических развилках научить одного Navigator выбирать момент для разворота."""
from collections import defaultdict
from pathlib import Path
import random
from unittest.mock import patch
import numpy as np
import torch

from achieved34_train import OUT as TRIPS
from archive_achieved_peak import PARENT
import elite_initializer as original
from frontier_data import FOLDER
from observed_reversals import OUT as FORKS
from own_grpo_transfer import transfer
from policy_impl import Navigator
from protocol import HERE, SEED, course, digest, read
import service_decision_student as service
import shared_prefix_training as pref

OUT=HERE/"observed-reversal-student"
ARMS=("retain","relative","absolute")


def register():
    probe=read(FORKS/"result.json")
    assert probe["eligible"]
    spec=dict(driver=digest(Path(__file__)),actual_forks=digest(FORKS/"result.json"),calculation=digest(HERE/"preference-gap-audit/result.json"),
              donor=digest(PARENT/"weights.pt"),optimizer=digest(HERE/"elite_initializer.py"),paired_loss=digest(HERE/"shared_prefix_training.py"),
              sampler=digest(HERE/"service_decision_student.py"),seed=SEED,device="cuda",prep=pref.STEPS,online=pref.ONLINE,
              design="All observed non-ties from 5529 native pairs with a repeated direction after a successful move. Neither stock, solver nor hindsight critical time selects cases. In each family and winning-action class hold out approximately one fifth of the original parents for preference diagnostics. Keep their fork labels out of the training draws; native replay anchors are the preexisting archives, so this is not globally unseen geometry. Each 96-example batch consists of 48 original native positives, 24 ordinary donor occupancy anchors and 12+12 decisions where physical reversal or straight continuation won. Same parent/family draws and Adam in all treatments. Retain uses donor-relative binary target .5; relative uses (1+native return gap)/2, absolute uses the same target without subtracting the donor logit gap. One standard Navigator, no action masking, extra inputs or change to the reward. Measure pair order and actual eight-way greedy agreement on the held preference parents for each winner class. Nominate each student by held native40, d32, d16, lower preparation budget. All three nominees get ordinary pooled G4 GRPO with sixteen starts and a fresh Adam on the original course; only independently replayed full greedy dev results count.")
    course.register(OUT/"registration.json",spec)
    return spec


def prepare():
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    source=read(FORKS/"result.json")
    kinds=source["parents"]
    held=set()
    for kind,parents in kinds.items():
        by=defaultdict(list)
        for t in parents: by[tasks[t]["family"]].append(t)
        for family,ids in sorted(by.items()):
            rng=random.Random(f"E103-reverse-split/{kind}/{family}")
            held.update(rng.sample(sorted(ids),min(len(ids)-1,round(len(ids)/5))))
    assert set(kinds["reverse"]).isdisjoint(kinds["straight"])
    cases=[]
    for kind,parents in sorted(kinds.items()):
        for t in sorted(parents):
            baseline=read(TRIPS/"cases"/(t+".json"))["greedy"]
            d=read(FORKS/"cases"/(t+".json"))
            assert d["baseline"]==digest(TRIPS/"cases"/(t+".json"))
            for fork in d["forks"]:
                if fork["label"]!=kind: continue
                alt=fork["ride"]
                step=fork["step"]
                w,l=(alt,baseline) if kind=="reverse" else (baseline,alt)
                assert w["success"] and not l["success"] and w["commands"][:step]==l["commands"][:step]
                cases.append(dict(task=t,kind=kind,prefix=w["commands"][:step],best=int(w["commands"][step]),worst=int(l["commands"][step]),
                                  fit_delta=w["actual_return"]-l["actual_return"],held=t in held,step=step))
    assert len(cases)==source["totals"]["straight"]+source["totals"]["reverse"]
    train_shapes={tasks[c["task"]]["geometry"] for c in cases if not c["held"]}
    held_shapes={tasks[t]["geometry"] for t in held}
    assert train_shapes.isdisjoint(held_shapes)
    course.register(OUT/"result.json",dict(source=digest(FORKS/"result.json"),held_parents=sorted(held),cases=cases))


def load():
    with patch.object(pref,"OUT",OUT):
        data,table,opts,cases=pref.load()
    family={r["task_id"]:r["family"] for r in read(FOLDER/"train.json")["native"]}
    groups={k:defaultdict(lambda:defaultdict(list)) for k in ("reverse","straight")}
    for i,c in enumerate(cases):
        if not c["held"]: groups[c["kind"]][family[c["task"]]][c["task"]].append(i)
    strata=tuple([[v[t] for t in sorted(v)] for _,v in sorted(groups[k].items())] for k in groups)
    return data,table,opts[:-1]+strata,cases


@torch.inference_mode()
def agreement(model,data,offset,cases):
    actor=Navigator().eval()
    actor.load_state_dict(torch.load(model,map_location="cpu",weights_only=True)["state"])
    groups={k:[] for k in ("reverse","straight")}
    ids=np.array([i for i,c in enumerate(cases) if c["held"]],dtype=np.int64)
    for start in range(0,len(ids),32):
        ii=ids[start:start+32]
        idx=offset+ii
        q=actor(torch.as_tensor(data["grids"][idx],dtype=torch.uint8),torch.as_tensor(data["geometry"][idx],dtype=torch.long),
                torch.as_tensor(data["local"][idx],dtype=torch.float32))
        for i,z in zip(ii,q,strict=True):
            c=cases[i]
            groups[c["kind"]].append((c["task"],bool(z[c["best"]]>z[c["worst"]]),int(z.argmax())==c["best"]))
    return {k:dict(n=len(v),parents=len({t for t,_,_ in v}),pair=sum(a for _,a,_ in v),greedy=sum(a for _,_,a in v)) for k,v in groups.items()}


def check():
    torch.set_num_threads(1)
    spec=register()
    prepare()
    data,table,opts,cases=load()
    rng=np.random.default_rng(SEED)
    for _ in range(250):
        ids=service.sample(rng,opts,None)
        assert np.all(ids[:48]<opts[2]) and np.all((ids[48:72]>=opts[2])&(ids[48:72]<opts[3]))
        sampled=[cases[j-opts[3]] for j in ids[72:]]
        assert all(not c["held"] for c in sampled) and [c["kind"] for c in sampled]==["reverse"]*12+["straight"]*12
    baseline=agreement(PARENT/"weights.pt",data,opts[3],cases)
    assert baseline["reverse"]["greedy"]==0 and baseline["straight"]["greedy"]==baseline["straight"]["n"]
    deltas=table[-1].double()
    original_gaps=table[-2].double()
    target=.5+.5*deltas
    relative_cannot=(torch.sigmoid(-original_gaps)>=target)&(target<1)
    nfail=int(relative_cannot.sum())
    course.register(OUT/"check.json",dict(code=spec["driver"],cases=len(cases),held=baseline,batches=250,
                    relative_pair_optimum_still_wrong=nfail,paired_objective=digest(pref.OUT/"training-check.json")))
    print("Physical reversal targets",len(cases),"held",baseline,"relative optimum wrong",nfail,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert torch.cuda.is_available() and spec["driver"]==read(OUT/"check.json")["code"]
    torch.set_num_threads(1)
    data,raw,opts,cases=load()
    table=tuple(v.cuda() for v in raw)
    held=read(FOLDER/"probe.json")
    outcomes=[]
    for b in pref.STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(common=digest(OUT/"registration.json"),arm=arm))
            vtable=table if arm!="absolute" else (*table[:3],torch.zeros_like(table[3]),table[4])
            def loss(q,ids,w): return pref.objective(q,ids,w,vtable,arm!="retain")
            with patch.object(original,"OUT",dest),patch.object(original,"PARENT",PARENT),patch.object(original,"draw",service.sample),patch.object(original,"objective",loss):
                r=original.train("warm",b,data,opts,None,held)
            folder=dest/"models/warm"/str(b)
            diag=agreement(folder/"weights.pt",data,opts[3],cases)
            course.register(folder/"held-reversal-agreement.json",dict(weights=r["weights"],scores=diag))
            outcomes.append(dict(arm=arm,step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],agreement=diag,
                                 **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data,raw,table,vtable
    nominees={a:max((r for r in outcomes if r["arm"]==a),key=lambda r:(r["native"],r["d32"],r["d16"],-r["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=outcomes,nominees=nominees))
    comparison={}
    for a,r in nominees.items():
        comparison[a]=transfer("observed-reverse-"+a,OUT/a/"models/warm"/str(r["step"]),pref.ONLINE)
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=comparison))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
