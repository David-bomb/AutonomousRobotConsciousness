"""Продолжить один и тот же Adam на исходных финишах и при подмешивании достигнутых целей."""
from hashlib import blake2b
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from achieved_elite_data import MAPS, OUT
from elite_data import OUT as BASE
import elite_initializer as original
from family_report import publish
from frontier_data import FOLDER
import measure
import night
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, course, digest, read
from retry_candidates import OUT as BANK
from retry_course import RetrySchedule

ARMS=("native-more","achieved-more")
FIRST=(12288,16384)
EXTRA=(24576,32768)
ONLINE=(4096,16384,65536,131072)
INITIAL=BASE/"models/warm/8192"
base_draw=original.draw


def register():
    initial=read(INITIAL/"summary.json")
    state=INITIAL.parent/"state.pt"
    assert read(INITIAL/"dev-native-cpu-replay.json")["weights"]==initial["weights"] and initial["dev"]==28
    data=read(OUT/"data-registration.json")
    spec=dict(driver=digest(Path(__file__)),preparer=digest(HERE/"elite_initializer.py"),device="cuda",
        start_weights=initial["weights"],start_state=digest(state),baseline_registration=digest(BASE/"registration.json"),
        data_registration=digest(OUT/"data-registration.json"),source_positive_tasks=len(data["tasks"]),
        original_geometries=428,combined_geometries=data["union_geometry"],seed=SEED,arms=ARMS,
        start_updates=8192,first_cumulative_updates=FIRST,extra_cumulative_updates=EXTRA,lr=.0001,T=.25,
        match="Exact copy of the warm 8192-step model, Adam moments, original sample RNG, cumulative loss. Control continues the same full 96 sample stream. Mixed branch keeps first 48, replaces last 48 by reached-goal positive actions. Auxiliary generator seeded by hash of the current original batch for exact resume. Family, native parent, attained goal, orientation and time are sampled uniformly in this order.",
        extension="If either arm improves native40 above 13 or dev above 28 by 16384 cumulative updates, run both to 24576 and 32768.",
        selection="Per arm rank by held-native40, d32, d16, lower budget. Transfer both nominated weights with fresh Adam to G4 GRPO, 16 starts, lr=.000025, 4096/16384/65536/131072 physical commands. Target is verified after online training.",
        reward="Identical observed terminal reward on each own successfully completed physical journey; original and varied goals kept separate in accounting.")
    course.register(OUT/"registration.json",spec)
    return spec


def datasets():
    native,families,bounds=original.load()
    spec=read(OUT/"data.json")
    total=spec["totals"]["states"]
    extra={}
    start=0
    for i,chunk in enumerate(spec["shards"]):
        path=OUT/"data"/f"{i:02d}.npz"
        assert digest(path)==chunk["sha"]
        end=start+chunk["states"]
        with np.load(path,allow_pickle=False) as shard:
            for k in shard.files:
                v=shard[k]
                if k not in extra:
                    extra[k]=np.empty((total,*v.shape[1:]),dtype=v.dtype)
                extra[k][start:end]=v
        start=end
    assert start==total
    ids=read(OUT/"data-registration.json")["tasks"]
    keys=extra["task"].astype(np.int32)*8+extra["orientation"]
    offsets=np.flatnonzero(np.r_[True,keys[1:]!=keys[:-1],True])
    assert np.array_equal(keys[offsets[:-1]],np.arange(8*len(ids))) and (np.ptp(np.diff(offsets).reshape(-1,8),axis=1)==0).all()
    origin=read(MAPS/"sources.json")
    maps={r["task_id"]:r for pool in read(MAPS/"train.json").values() for r in pool}
    by_family={}
    for i,tid in enumerate(ids):
        by_family.setdefault(maps[tid]["family"],{}).setdefault(origin[tid]["task"],[]).append(i)
    nested=[[options[parent] for parent in sorted(options)] for family,options in sorted(by_family.items())]
    return native,families,bounds,extra,nested,offsets


def draw_mixed(rng,families,bounds,native_size,nested,offsets):
    indices=base_draw(rng,families,bounds)
    entropy=blake2b(indices.astype("<i8").tobytes(),digest_size=16,person=b"E103-goals").digest()
    aux=np.random.default_rng(int.from_bytes(entropy,"little"))
    n=len(indices)//2
    chosen=[]
    for family_idx in aux.integers(len(nested),size=n):
        parents=nested[family_idx]
        options=parents[aux.integers(len(parents))]
        chosen.append(options[aux.integers(len(options))])
    keys=8*np.asarray(chosen)+aux.integers(8,size=n)
    indices[n:]=native_size+aux.integers(offsets[keys],offsets[keys+1])
    return indices


class Column:
    def __init__(self,native,extra,grid=False):
        self.native=native
        self.extra=extra
        self.grid=grid

    def __getitem__(self,indices):
        mask=indices>=len(self.native)
        values=np.empty((len(indices),*self.native.shape[1:]),dtype=self.native.dtype)
        values[~mask]=self.native[indices[~mask]]
        extra=self.extra[indices[mask]-len(self.native)]
        if self.grid:
            unpacked=np.empty((len(extra),*self.native.shape[1:]),dtype=self.native.dtype)
            unpacked[:,:,::2]=extra&15
            unpacked[:,:,1::2]=extra>>4
            values[mask]=unpacked
        else:
            values[mask]=extra
        return values


def seed_state(root,reg):
    path=root/"models/warm/state.pt"
    if path.exists():
        return
    source=INITIAL.parent/"state.pt"
    assert digest(source)==reg["start_state"]
    ck=torch.load(source,map_location="cpu",weights_only=False)
    fixed=torch.load(INITIAL/"weights.pt",map_location="cpu",weights_only=True)["state"]
    assert ck["step"]==8192 and ck["adam"]["state"] and all(torch.equal(v,fixed[k]) for k,v in ck["net"].items())
    assert ck["registration"]==reg["baseline_registration"] and ck["arm"]=="warm"
    ck["registration"]=digest(root/"registration.json")
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    torch.save(ck,tmp)
    tmp.replace(path)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    assert (HERE/"expanded-elite/complete.json").exists() and torch.cuda.is_available()
    reg=register()
    assert read(OUT/"check.json")["driver"]==reg["driver"]
    native,families,bounds,extra,nested,offsets=datasets()
    n=len(native["grids"])
    mixed={k:Column(native[k],extra["packed_grid" if k=="grids" else k],k=="grids") for k in ("grids","geometry","local","action","reward")}
    def sample(rng,families,bounds):
        return draw_mixed(rng,families,bounds,n,nested,offsets)
    held=read(FOLDER/"probe.json")
    points=[]
    def pair(budget):
        for arm in ARMS:
            root=OUT/arm
            course.register(root/"registration.json",dict(arm=arm,common=digest(OUT/"registration.json"),data=digest(OUT/"data.json")))
            seed_state(root,reg)
            with patch.object(original,"OUT",root),patch.object(original,"draw",sample if arm=="achieved-more" else base_draw):
                p=original.train("warm",budget,mixed if arm=="achieved-more" else native,families,bounds,held)
            points.append(dict(arm=arm,step=budget,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                             **{b:p["probe"][b]["wins"] for b in ("native","d32","d16")}))
    for budget in FIRST:
        pair(budget)
    if any(p["native"]>13 or p["dev"]>28 for p in points):
        for budget in EXTRA:
            pair(budget)
    del native,mixed,extra
    nominees={}
    for arm in ARMS:
        p=max((p for p in points if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"]))
        nominees["own-"+arm]=p
    course.register(OUT/"nominations.json",dict(nominees=nominees,candidates=points))
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    decision=BANK/"decisions/uniform-diagnostic.json"
    saved=measure.initialize
    def initialize(origin,seed):
        learner=saved("grpo",seed)
        assert not learner.optim.state
        p=nominees[origin]
        path=OUT/p["arm"]/"models/warm"/str(p["step"])/"weights.pt"
        assert digest(path)==p["weights"]
        learner.net.load_state_dict(torch.load(path,map_location="cuda",weights_only=True)["state"])
        for group in learner.optim.param_groups:
            group["lr"]=.000025
        return learner
    results=[]
    for budget in ONLINE:
        for origin,p in nominees.items():
            cfg=dict(method="grpo",group=4,origin=origin,course="achieved-elite-transfer",seed=SEED,budget=budget,
                     starts_per_batch=WIDTH,learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),
                     selection_file=decision.name,selection_sha=digest(decision),source_weights=p["weights"])
            with patch.object(night,"initialize",initialize),patch.object(measure,"initialize",initialize),patch.object(night,"fit",fit_pooled):
                point=night.run(cfg,bank,rows,RetrySchedule)
            parent=OUT/p["arm"]/"models/warm"/str(p["step"])
            assert read(HERE/"baselines"/f"{origin}-{SEED}"/"dev/rides.json")==read(parent/"dev/rides.json")
            if point["dev"]>=50:
                night.verify_candidate(cfg,point)
                publish()
                return
            results.append(dict(origin=origin,budget=budget,dev=point["dev"],stage=point["stage"],weights=point["weights"],
                                commands=point["commands"],updates=point["updates"]))
            publish()
    course.register(OUT/"complete.json",dict(nominations=digest(OUT/"nominations.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
