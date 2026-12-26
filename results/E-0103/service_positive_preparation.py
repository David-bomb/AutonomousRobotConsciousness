"""Сопоставить парные сервисные префиксы в подготовке, ранее приведшей к 34 на dev."""
from hashlib import blake2b
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

import achieved_elite as earlier
from consensus_student import Joined
import elite_initializer as original
from frontier_data import FOLDER
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course, digest, read
from repeated_ride_training import PackedGrids
from service_goal_course import probe
from service_positive_pack import OUT

ARMS=("safe","hard")
BUDGETS=earlier.FIRST+earlier.EXTRA


def register():
    old=earlier.register()
    spec=dict(code=digest(Path(__file__)),bank=digest(OUT/"data.json"),sources=digest(OUT/"data-registration.json"),
              source_state=old["start_state"],source_weights=old["start_weights"],control=digest(earlier.OUT/"complete.json"),
              seed=SEED,device="cuda",prep=BUDGETS,online=earlier.ONLINE,trainer=digest(HERE/"elite_initializer.py"),
              design="Start from the exact 8192-step model, Adam moments and sample RNG of the previously successful achieved-goal preparation. Keep the same original 48 native and first 36 hindsight samples from all 1865 strata per 96-example batch. Replace the remaining 12 with true positive pre-action states: identical family, original parent on the 78-map subset, matched pair, orientation and continuous relative time. In one arm the target has a physically safe geodesic and requires service, in the other all shortest geometric paths are impossible and service requires a detour. The original 48+48 archived arm is a separate control. Unmodified native return-weighted objective, no planner labels, no held preparation examples. Report the 17 held pairs at each point, select by native40/d32/d16/earlier budget, and transfer each nominee to regular online G4/16-start GRPO. If an arm beats original online34, repeat it and the same-budget original nominee on seed+1.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def layout():
    meta=read(OUT/"data.json")
    ids=meta["ids"]
    assert ids==[k for s in meta["shards"] for k in s["ids"]]
    periods=np.r_[0,np.cumsum(np.repeat([n for s in meta["shards"] for n in s["lengths"]],8))]
    assert periods[-1]==meta["states"]
    ix={t:i for i,t in enumerate(ids)}
    family={r["task_id"]:r["family"] for r in read(FOLDER/"train.json")["native"]}
    by={}
    for t,pairs in sorted(meta["parents"].items()):
        by.setdefault(family[t],[]).append([{a:ix[p[a]] for a in ARMS} for p in pairs])
    return meta,([by[f] for f in sorted(by)],periods)


def new_indices(base,bands,arm):
    families,periods=bands
    entropy=blake2b(base.astype("<i8").tobytes(),digest_size=16,person=b"E103-service").digest()
    rng=np.random.default_rng(int.from_bytes(entropy,"little"))
    indices=[]
    for f in rng.integers(len(families),size=12):
        parents=families[f]
        pairs=parents[rng.integers(len(parents))]
        pair=pairs[rng.integers(len(pairs))]
        key=pair[arm]*8+rng.integers(8)
        indices.append(periods[key]+int(rng.random()*(periods[key+1]-periods[key])))
    return np.asarray(indices)


def load():
    raw,f,b,old,tasks,old_bounds=earlier.datasets()
    n=len(raw["action"])
    offset=n+int(old_bounds[-1])
    fields=("grids","geometry","local","action","reward")
    old_mix={k:earlier.Column(raw[k],old["packed_grid" if k=="grids" else k],k=="grids") for k in fields}
    meta,bands=layout()
    extra={}
    pos=0
    for i,chunk in enumerate(meta["shards"]):
        path=OUT/"shards"/f"{i:03d}.npz"
        assert digest(path)==chunk["sha"]
        end=pos+chunk["states"]
        with np.load(path,allow_pickle=False) as shard:
            for k in shard.files:
                a=shard[k]
                if k not in extra: extra[k]=np.empty((meta["states"],*a.shape[1:]),dtype=a.dtype)
                extra[k][pos:end]=a
        pos=end
    assert pos==meta["states"]
    extra["grids"]=PackedGrids(extra.pop("packed_grid"))
    return {k:Joined(old_mix[k],extra[k],offset) for k in fields},(f,b,n,tasks,old_bounds,bands,offset)


def draw(rng,options,arm):
    f,b,n,tasks,bounds,bands,offset=options
    base=earlier.draw_mixed(rng,f,b,n,tasks,bounds)
    base[-12:]=offset+new_indices(base,bands,arm)
    return base


def check():
    spec=register()
    meta,(families,periods)=layout()
    matched={p["safe"]:p["hard"] for f in families for parent in f for p in parent}
    assert len(matched)==140 and len(meta["parents"])==78
    rng=np.random.default_rng(SEED)
    reached=set()
    for _ in range(500):
        base=rng.integers(100000,size=96)
        z=[new_indices(base,(families,periods),a) for a in ARMS]
        ks=[np.searchsorted(periods[1:],v,side="right") for v in z]
        assert np.array_equal(ks[0]%8,ks[1]%8)
        assert [matched[int(t)//8] for t in ks[0]]==(ks[1]//8).tolist()
        u=[(v-periods[k]+.5)/(periods[k+1]-periods[k]) for v,k in zip(z,ks,strict=True)]
        tolerance=sum(.5/(periods[k+1]-periods[k]) for k in ks)
        assert np.all(abs(u[0]-u[1])<=tolerance+1e-12)
        reached.update((ks[0]//8).tolist())
    assert reached==set(matched)
    course.register(OUT/"training-check.json",dict(code=spec["code"],draws=6000,pairs=len(matched),states=int(periods[-1]),
                    original_sampler=digest(HERE/"achieved_elite.py"),base_states_per_batch=84))
    print("Paired service preparation",len(matched),"pairs",periods[-1],"states",flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert torch.cuda.is_available() and spec["code"]==read(OUT/"training-check.json")["code"]
    torch.set_num_threads(1)
    data,opts=load()
    held=read(FOLDER/"probe.json")
    old=earlier.register()
    points=[]
    for b in BUDGETS:
        for a in ARMS:
            dest=OUT/a
            course.register(dest/"registration.json",dict(common=digest(OUT/"training-registration.json"),arm=a))
            earlier.seed_state(dest,old)
            def sample(rng,opts,unused): return draw(rng,opts,a)
            with patch.object(original,"OUT",dest),patch.object(original,"draw",sample):
                r=original.train("warm",b,data,opts,None,held)
            folder=dest/"models/warm"/str(b)
            points.append(dict(arm=a,step=b,dev=r["dev"],stage=r["stage"],held_services=probe(folder),
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data
    nominees={a:max((r for r in points if r["arm"]==a),key=lambda r:(r["native"],r["d32"],r["d16"],-r["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    results={}
    for a,r in nominees.items():
        results[a]=transfer("service-pos-"+a,OUT/a/"models/warm"/str(r["step"]),earlier.ONLINE)
        if (HERE/"verified-target.json").exists(): return
    a,peak=max(((a,p) for a,items in results.items() for p in items),key=lambda v:(v[1]["dev"],v[1]["stage"],-v[1]["budget"]))
    if peak["dev"]>34:
        control=read(earlier.OUT/"nominations.json")["nominees"]["own-achieved-more"]
        budgets=[k for k in earlier.ONLINE if k<=peak["budget"]]
        for tag,folder in ((a,OUT/a/"models/warm"/str(nominees[a]["step"])),("original",earlier.OUT/control["arm"]/"models/warm"/str(control["step"]))):
            results[tag+"-repeat"]=transfer("service-pos-"+tag,folder,budgets,SEED+1)
            if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
