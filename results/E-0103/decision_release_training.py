"""Подготовить единственную политику на собственных удачных командах с общим набором родителей."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

from decision_release import OUT as TRIAL
from early_family39 import LEADER
import elite_budget_checkpoint as prep
from frontier_data import FOLDER
import iterated_native as base
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course,digest,read
from rotation_probe import action_map
from service_leaf_training import STEPS,ONLINE,TARGET,inputs,loss,policy
from transfer_nominees import transfer_nominees

OUT=HERE/"decision-student"
ARMS=("random","different","prefix","last")


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(LEADER/"weights.pt"),
              bank=digest(base.OUT/"data.json"),diagnostic=digest(TRIAL/"result.json"),train=digest(FOLDER/"train.json"),
              held=digest(FOLDER/"probe.json"),code={f:digest(HERE/f) for f in ("elite_budget_checkpoint.py","iterated_native.py","service_leaf_training.py",
                 "transfer_nominees.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
              arms=ARMS,batch=96,steps=STEPS,lr=.0001,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
              design="Start from 39. In every batch keep 80 paired soft targets from frozen 39 at successful native training observations. Draw 16 successful actions uniformly by family, parent from the 356 studied in decision-release, orientation, and quantile along eligible times. Four sets of times: full tape, all differences to native 39, differences through first winning greedy release, or last such difference only. A single return-weighted categorical loss. Same positive command and actual return of original tape at the selected time. Selection by native40/d32/d16/earlier plus unique best prep by dev/stage/earlier. Fresh pooled GRPO, no intervention at evaluation. Repeat winner and control to peak on seed+1 if beating 39 and all-time control. Stop on verified online dev>=50.")
    course.register(OUT/"registration.json",spec)
    return spec


def groups(raw,bounds,ids):
    result=read(TRIAL/"result.json")
    rows={}
    for file,h in result["files"].items():
        assert h==digest(TRIAL/file)
        rows.update(read(TRIAL/file))
    assert len(rows)==356 and set(rows).issubset(ids)
    assert read(TRIAL/"registration.json")["actor"]==digest(LEADER/"weights.pt")
    eligible={k:{} for k in ARMS}
    fam={}
    remap=np.array([action_map(i%4,bool(i//4)) for i in range(8)])
    count=Counter()
    for i,tid in enumerate(ids):
        if tid not in rows:continue
        row=rows[tid]
        fam.setdefault(row["family"],[]).append(i)
        seq=row["demo"]
        times=row["positions"]
        valid=row["required"]
        assert times==[t for t,(a,b) in enumerate(zip(seq,row["predicted"],strict=True)) if a!=b]
        assert valid and valid==times[:len(valid)] and len(row["trials"])==len(valid)
        for t,trial in zip(valid,row["trials"],strict=True):
            assert trial["commands"].startswith(seq[:t+1]) and bool(trial["success"])==(t==valid[-1])
        actual=raw["action"][np.arange(bounds[8*i],bounds[8*i+8])].reshape(8,len(seq))
        assert np.array_equal(actual,remap[:,np.array([int(a) for a in seq])])
        for arm,p in zip(ARMS,(range(len(seq)),times,valid,valid[-1:]),strict=True):
            eligible[arm][i]=np.array(p,dtype=np.int64)
            count[arm]+=len(p)
    assert count["prefix"]==1601 and count["different"]==3160 and count["last"]==356 and len(fam)==10
    return [v for k,v in sorted(fam.items())],eligible,count


def draw(rng,opts,bounds,families,eligible):
    chosen=base.sample(rng,opts,bounds)
    family=rng.integers(len(families),size=16)
    frac=rng.random(16)
    orientation=rng.integers(8,size=16)
    u=rng.random(16)
    for j in range(16):
        keys=families[family[j]]
        par=keys[int(len(keys)*frac[j])]
        pool=eligible[par]
        chosen[80+j]=bounds[8*par+orientation[j]]+pool[int(u[j]*len(pool))]
    return chosen


def check():
    torch.set_num_threads(1)
    raw,arms,bounds,_,ids=base.load()
    fam,elig,count=groups(raw,bounds,ids)
    gen={k:np.random.default_rng(SEED) for k in ARMS}
    maps=set()
    orientations=Counter()
    for _ in range(500):
        draws=[draw(gen[k],arms["expanded"],bounds,fam,elig[k]) for k in ARMS]
        codes=[np.searchsorted(bounds[1:],a,side="right") for a in draws]
        assert all(np.array_equal(a[:80],draws[0][:80]) for a in draws)
        assert all(np.array_equal(c,codes[0]) for c in codes)
        for code,id_ in zip(codes[0][-16:],draws[-1][-16:],strict=True):
            maps.add(int(code//8))
            orientations[int(code%8)]+=1
            assert id_-bounds[code]==elig["prefix"][code//8][-1]
    assert len(maps)==356 and len(orientations)==8
    assert read(HERE/"leaf-departures/check.json")["gradient_max_error"]<1.e-10
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),pairs=48000,hard=8000,
        maps=len(maps),orientations=orientations,counts=count,shared_objective=digest(HERE/"leaf-departures/check.json")))
    print(read(OUT/"check.json"),flush=True)


def nominate(check):
    raw,arms,bounds,_,ids=base.load()
    families,eligible,counts=groups(raw,bounds,ids)
    assert counts==check["counts"]
    teacher=policy(LEADER/"weights.pt","cuda")
    data=dict(raw,action=np.arange(int(bounds[len(ids)*8]),dtype=np.int64))
    held=read(FOLDER/"probe.json")
    def objective(q,positions,w):
        idx=positions.detach().cpu().numpy()
        with torch.no_grad():
            t=(teacher(*inputs(raw,idx[:80],"cuda"))/.25).softmax(1)
            a=torch.as_tensor(raw["action"][idx],device=q.device,dtype=torch.long)
        return loss(q,t,a,w)
    results=[]
    for step in STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(common=check["registration"],arm=arm,check=digest(OUT/"check.json")))
            def sample(rng,opts,bounds):
                return draw(rng,opts,bounds,families,eligible[arm])
            with patch.object(prep,"OUT",dest),patch.object(prep,"PARENT",LEADER),patch.object(prep,"draw",sample),patch.object(prep,"objective",objective):
                p=prep.train("warm",step,data,arms["expanded"],bounds,held)
            results.append(dict(arm=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                             **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    nominees={"release-"+a:max((p for p in results if p["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in ARMS}
    best=max(results,key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if best not in nominees.values():nominees["release-prep-top"]=best
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"diagonal-projection/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    nominate(check)
    nominees=read(OUT/"nominations.json")["nominees"]
    def parent(p):return OUT/p["arm"]/"models/warm"/str(p["step"])
    outcomes=transfer_nominees(nominees,ONLINE,parent)
    if outcomes is None or TARGET.exists():return
    control={x["budget"]:x["dev"] for x in outcomes if x["origin"]=="release-random"}
    candidates=[x for x in outcomes if x["dev"]>max(39,control[x["budget"]])]
    repeat={}
    if candidates:
        winner=max(candidates,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        for b in ONLINE:
            for tag in ("release-random",winner["origin"]):
                repeat.setdefault(tag,[]).extend(transfer(tag,parent(nominees[tag]),[b],SEED+1))
                if TARGET.exists():return
            if b==winner["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=outcomes,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]: main()
    else: raise SystemExit("Use --check or no arguments")
