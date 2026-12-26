"""Отделить добавление прямых поездок от уникальных исходных финишей после обратного сбора."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import elite_initializer as trainer
import remaining_native_training as base
import repeated_ride_training as packed
from consensus_student import Joined
from frontier_data import FOLDER
from own_grpo_transfer import transfer
from protocol import HERE,SEED,course,digest,read
from reverse_native_expansion import OUT

ARMS=("direct730","inverse771")


def register():
    d=read(OUT/"data.json")
    assert d["eligible"] and d["coverage"]["maps"]==771
    spec=dict(code=digest(Path(__file__)),new=digest(OUT/"data.json"),base=digest(base.OUT/"registration.json"),
              baseline_check=digest(base.OUT/"check.json"),source=digest(base.PARENT/"weights.pt"),seed=SEED,device="cuda",
              prep=trainer.STEPS,online=base.ONLINE,
              design="Extend the already registered uniform725 arm, using the same online34 initialization, optimizer, 96 "
              "examples per update and uniform family/parent/orientation/time draws. Add five new direct-native parents, then "
              "41 additional strictly inverse-only parents. Preserve exact common tapes, including both-direction successes. "
              "Use an independent jumped RNG to substitute new parents with their true family share. All three inputs match "
              "exactly when no addition is selected; native730 and inverse771 remain identical on every sample not assigned "
              "to an inverse-only parent. Reuse the published uniform725 preparation and online outcomes. Rank separately by "
              "held native40/d32/d16/earlier update and apply native G4 x16 GRPO to each new nominee. Training uses only "
              "real physical observations/actions from original A to B; direction of acquisition is never a network feature.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def load():
    first,fs,bounds=base.load()
    with patch.object(packed,"OUT",OUT):
        extra,_,(edges,ends)=packed.load()
    assert np.array_equal(edges,np.arange(47))
    data={k:Joined(first[k],extra[k],int(bounds[-1])) for k in ("geometry","local","grids","action","reward")}
    layout=np.r_[bounds,bounds[-1]+ends[1:]]
    ids=read(base.OUT/"data.json")["selected"]
    new=read(OUT/"data.json")
    tags={r["task_id"]:r["family"] for r in read(FOLDER/"train.json")["native"]}
    extra_ids=new["selected"]
    direct=set(new["direct"])
    families=[]
    for old,recent in fs:
        family=tags[ids[old[0]]]
        assert all(tags[ids[i]]==family for i in list(old)+list(recent))
        groups=[[len(ids)+i for i,t in enumerate(extra_ids) if tags[t]==family and (t in direct)==d] for d in (True,False)]
        families.append((old,recent,*[np.array(g,dtype=np.int32) for g in groups]))
    return data,families,layout,fs,bounds


def sample(rng,fs,bounds,arm):
    family=rng.integers(len(fs),size=trainer.BATCH)
    old_q,recent_q,gate,fraction=rng.random((4,trainer.BATCH))
    ori=rng.integers(8,size=trainer.BATCH)
    direct_gate,inverse_gate,dq,iq=np.random.Generator(rng.bit_generator.jumped()).random((4,trainer.BATCH))
    parent=np.empty(trainer.BATCH,dtype=np.int32)
    kind=np.zeros(trainer.BATCH,dtype=np.int8)
    for i,(old,recent,direct,inverse) in enumerate(fs):
        mask=family==i
        n=len(old)+len(recent)
        parent[mask]=old[(old_q[mask]*len(old)).astype(np.int32)]
        if len(recent):
            use=mask & (gate<len(recent)/n)
            parent[use]=recent[(recent_q[use]*len(recent)).astype(np.int32)]
        if len(direct) and arm!="control":
            use=mask & (direct_gate<len(direct)/(n+len(direct)))
            parent[use]=direct[(dq[use]*len(direct)).astype(np.int32)]
            kind[use]=1
        if len(inverse) and arm=="inverse771":
            use=mask & (inverse_gate<len(inverse)/(n+len(direct)+len(inverse)))
            parent[use]=inverse[(iq[use]*len(inverse)).astype(np.int32)]
            kind[use]=2
    key=parent*8+ori
    ix=bounds[key]+(fraction*(bounds[key+1]-bounds[key])).astype(np.int64)
    return ix,parent,kind


def check():
    spec=register()
    data,fs,bounds,prior,oldbounds=load()
    gens=[np.random.default_rng(SEED) for _ in range(4)]
    seen=[set() for _ in range(3)]
    exposure=np.zeros(3,np.int64)
    for _ in range(500):
        previous=base.sample(gens[0],prior,oldbounds,"uniform725")
        rows=[sample(g,fs,bounds,a) for g,a in zip(gens[1:],("control",*ARMS),strict=True)]
        a,b,c=rows
        assert np.array_equal(a[0],previous[0]) and np.array_equal(a[1],previous[1]) and all(g.bit_generator.state==gens[0].bit_generator.state for g in gens)
        assert np.array_equal(a[0][b[2]==0],b[0][b[2]==0]) and np.array_equal(b[0][c[2]!=2],c[0][c[2]!=2])
        for i,(idx,parent,kind) in enumerate(rows):
            seen[i].update(parent.tolist())
            exposure[i]+=int((kind!=0).sum())
            assert np.all(data["reward"][idx]>=.849999)
    assert list(map(len,seen))==[725,730,771] and 0==exposure[0]<exposure[1]<exposure[2]
    course.register(OUT/"training-check.json",dict(code=spec["code"],draws=500*trainer.BATCH,distinct=list(map(len,seen)),
                    additional_presentations=exposure.tolist(),matched_original_rng=True))
    print("Native direction acquisition matched training banks",list(map(len,seen)),exposure.tolist(),flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert (base.OUT/"complete.json").exists() and read(OUT/"training-check.json")["code"]==spec["code"] and torch.cuda.is_available()
    data,fs,bounds,_,_=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for b in trainer.STEPS:
        for arm in ARMS:
            dest=OUT/arm
            course.register(dest/"registration.json",dict(arm=arm,common=digest(OUT/"training-registration.json")))
            def draw(rng,families,layout): return sample(rng,families,layout,arm)[0]
            with patch.object(trainer,"OUT",dest),patch.object(trainer,"PARENT",base.PARENT),patch.object(trainer,"draw",draw):
                p=trainer.train("warm",b,data,fs,bounds,held)
            points.append(dict(arm=arm,step=b,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                               **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data
    nominees={a:max((p for p in points if p["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in ARMS}
    old=read(base.OUT/"nominations.json")["nominees"]["uniform725"]
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees,baseline=old))
    outcomes={"uniform725":read(base.OUT/"complete.json")["outcomes"]["uniform725"]}
    for a,p in nominees.items():
        outcomes[a]=transfer("reverse-acquired-"+a,OUT/a/"models/warm"/str(p["step"]),base.ONLINE)
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=outcomes))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
