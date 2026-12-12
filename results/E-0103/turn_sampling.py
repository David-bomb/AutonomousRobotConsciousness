"""Сопоставить равномерное время и повышенную долю поворотов на тех же 655 успешных картах."""
from hashlib import blake2b
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

import elite_initializer as original
from frontier_data import FOLDER
import iterated_native as base
from leader_frontier import ACTOR
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read
from turn_profile import OUT as PROFILE, TURNS

OUT=HERE/"turn-sampling"


def register():
    profile=read(PROFILE/"result.json")
    assert profile["eligible"]
    spec=dict(driver=digest(Path(__file__)),profile=digest(PROFILE/"result.json"),bank=digest(base.OUT/"data.json"),
              control=digest(base.OUT/"training-registration.json"),donor=digest(ACTOR/"weights.pt"),seed=SEED,
              transfer=digest(HERE/"own_grpo_transfer.py"),updates=original.STEPS,online=base.ONLINE,device="cuda",
              design="Pair with the exact expanded 655-map arm in iterated-native. Same family, parent, physical orientation, original uniform timestamp, RNG and initialization. With independent probability 1/2 on parents with certified moved heading changes, replace the time by a uniform such turn on the same successful trajectory. Keep the actual reward-weighted action loss, fresh Adam, and uniform time everywhere else. Select by held native40, d32, d16, lower budget. Transfer both into the same G4 GRPO; reuse registered uniform control tapes.")
    course.register(OUT/"registration.json",spec)
    return spec


def options(ids,bounds):
    turns=[]
    for i,tid in enumerate(ids):
        row=read(PROFILE/"cases"/(tid+".json"))
        assert len(row["kinds"])==len(row["commands"])==bounds[8*i+1]-bounds[8*i]
        turns.append(np.asarray([j for j,k in enumerate(row["kinds"]) if k in TURNS],dtype=np.int64))
    return turns


def transform(uniform,bounds,turns):
    extra=np.random.default_rng(int.from_bytes(blake2b(uniform.astype("<i8").tobytes(),digest_size=16,person=b"E103-turn").digest(),"little"))
    code=np.searchsorted(bounds[1:],uniform,side="right")
    new=uniform.copy()
    for i in np.flatnonzero(extra.random(len(code))<.5):
        choices=turns[code[i]//8]
        if len(choices): new[i]=bounds[code[i]]+extra.choice(choices)
    return new


def check():
    spec=register()
    data,arms,bounds,_,ids=base.load()
    turns=options(ids,bounds)
    rng=np.random.default_rng(SEED)
    changed=seen=0
    families={r["task_id"]:r["family"] for r in read(FOLDER/"train.json")["native"]}
    by_family=set()
    for _ in range(550):
        u=base.sample(rng,arms["expanded"],bounds)
        v=transform(u,bounds,turns)
        assert np.array_equal(v,transform(u,bounds,turns))
        cu=np.searchsorted(bounds[1:],u,side="right")
        cv=np.searchsorted(bounds[1:],v,side="right")
        assert np.array_equal(cu,cv)
        for i in np.flatnonzero(u!=v):
            assert v[i]-bounds[cv[i]] in turns[cv[i]//8]
            by_family.add(families[ids[cv[i]//8]])
        changed+=int((u!=v).sum())
        seen+=len(v)
    assert changed>seen*.4 and len(by_family)==10
    course.register(OUT/"check.json",dict(driver=spec["driver"],matched_examples=seen,changed=changed,families=sorted(by_family),
                                         physical_data_check=digest(base.OUT/"check.json")))
    print("Matched native turn samples",seen,changed,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    assert (base.OUT/"complete.json").exists() and torch.cuda.is_available()
    spec=register()
    assert read(OUT/"check.json")["driver"]==spec["driver"]
    data,arms,bounds,_,ids=base.load()
    turns=options(ids,bounds)
    def draw(rng,opts,bounds):
        return transform(base.sample(rng,opts,bounds),bounds,turns)
    held=read(FOLDER/"probe.json")
    points=[]
    for b in original.STEPS:
        with patch.object(original,"OUT",OUT),patch.object(original,"PARENT",ACTOR),patch.object(original,"draw",draw):
            p=original.train("warm",b,data,arms["expanded"],bounds,held)
        points.append(dict(step=b,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                           **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data
    winner=max(points,key=lambda x:(x["native"],x["d32"],x["d16"],-x["step"]))
    control=read(base.OUT/"nominations.json")["nominees"]["iter-expanded"]
    course.register(OUT/"nomination.json",dict(points=points,winner=winner,control=control))
    outcomes=transfer("iter-turns",OUT/"models/warm"/str(winner["step"]),base.ONLINE)
    if not (HERE/"verified-target.json").exists():
        paired=[r for r in read(base.OUT/"complete.json")["outcomes"] if r["origin"]=="iter-expanded"]
        assert [r["budget"] for r in paired]==list(base.ONLINE)
        course.register(OUT/"complete.json",dict(control=paired,focused=outcomes,registration=digest(OUT/"registration.json")))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
