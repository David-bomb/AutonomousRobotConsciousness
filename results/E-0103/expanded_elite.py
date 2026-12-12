"""Сравнить вложенные по числу пройденных исходных карт выборки подготовки онлайн-GRPO."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import elite_initializer as original
from expanded_elite_data import BASE, OUT, main as ensure_data, register_plan
from family_report import publish
from frontier_data import FOLDER
import measure
import night
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, course, digest, read
from retry_candidates import OUT as BANK
from retry_course import RetrySchedule


def register():
    register_plan()
    spec=dict(data_plan=digest(OUT/"data-plan.json"),baseline=digest(BASE/"registration.json"),base_check=digest(BASE/"check.json"),
              trainer=digest(HERE/"elite_initializer.py"),code=digest(Path(__file__)),device="cuda",
              match="Reuse the identical warm helper, 25/100 parent, 128/512/2048/8192 Adam updates, lr=.0001, T=.25, family/map/orientation/time draws and seed. Baseline is the already frozen 428-map warm branch. Only the available map population changes.",
              transfer="Within each new size use exactly the same held-native40, d32, d16, lower-budget ranking and qualification as the 428-map warm control. Online GRPO G4 mixes 16 starts with fresh Adam .000025 on the identical 720-task course. 16384/65536/131072 physical commands; check dev/stage after each. Success requires verified online dev>=50.")
    course.register(OUT/"registration.json",spec)
    return spec


def load():
    meta=read(OUT/"data.json")
    banks=read(OUT/"banks.json")
    original_data=read(BASE/"data.json")
    assert digest(BASE/"data.json")==meta["original_data"] and meta["banks"]==digest(OUT/"banks.json")
    total=original_data["states"]+meta["added_states"]
    arrays={}
    offset=0
    for folder,chunks in ((BASE,original_data["shards"]),(OUT,meta["new_shards"])):
        for i,s in enumerate(chunks):
            path=folder/"data"/f"{i:02d}.npz"
            assert s["sha"]==digest(path)
            end=offset+s["states"]
            with np.load(path,allow_pickle=False) as data:
                for k in data.files:
                    v=data[k]
                    if k not in arrays:
                        arrays[k]=np.empty((total,*v.shape[1:]),dtype=v.dtype)
                    arrays[k][offset:end]=v
            offset=end
    ids=banks["old"]+banks["added"]
    assert len(set(ids))==len(ids) and offset==total
    key=arrays["parent"].astype(np.int32)*8+arrays["orientation"]
    bounds=np.flatnonzero(np.r_[True,key[1:]!=key[:-1],True])
    assert np.array_equal(key[bounds[:-1]],np.arange(8*len(ids)))
    assert bounds[8*428]==original_data["states"] and (np.ptp(np.diff(bounds).reshape(-1,8),axis=1)==0).all()
    fam={r["task_id"]:r["family"] for r in read(FOLDER/"train.json")["native"]}
    def families(size):
        labels={}
        for parent,tid in enumerate(ids[:size]):
            labels.setdefault(fam[tid],[]).append(parent)
        return [v for k,v in sorted(labels.items())]
    return arrays,bounds,families,banks


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    assert (HERE/"rollout-values/complete.json").exists() and torch.cuda.is_available()
    register()
    ensure_data()
    if (OUT/"complete.json").exists():
        return
    arrays,bounds,families,banks=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for budget in original.STEPS:
        for size in banks["sizes"]:
            root=OUT/f"size-{size}"
            course.register(root/"registration.json",dict(size=size,bank=digest(OUT/"banks.json"),data=digest(OUT/"data.json"),
                    experiment=digest(OUT/"registration.json"),base=428,states=int(bounds[8*size])))
            # Only selected parent IDs can be drawn; the underlying arrays are shared read-only.
            with patch.object(original,"OUT",root):
                p=original.train("warm",budget,arrays,families(size),bounds[:8*size+1],held)
            points.append(dict(size=size,step=budget,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                               **{b:p["probe"][b]["wins"] for b in ("native","d32","d16")}))
    del arrays
    nominees={}
    for size in banks["sizes"]:
        winner=max((p for p in points if p["size"]==size),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"]))
        if winner["native"]>=5 or winner["dev"]>=25:
            nominees[f"elite-size-{size}"]=winner
    course.register(OUT/"nominations.json",dict(candidates=points,nominees=nominees,
                                               control=digest(BASE/"nominations.json")))
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    decision=BANK/"decisions/uniform-diagnostic.json"
    original_init=measure.initialize
    def initialize(origin,seed):
        learner=original_init("grpo",seed)
        assert not learner.optim.state
        p=nominees[origin]
        weights=OUT/f"size-{p['size']}"/"models/warm"/str(p["step"])/"weights.pt"
        assert digest(weights)==p["weights"]
        learner.net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
        for group in learner.optim.param_groups:
            group["lr"]=.000025
        return learner
    outcomes=[]
    for budget in original.ONLINE:
        for origin,p in nominees.items():
            cfg=dict(method="grpo",group=4,origin=origin,course="elite-transfer",seed=SEED,budget=budget,
                     starts_per_batch=WIDTH,learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),
                     selection_file=decision.name,selection_sha=digest(decision),source_weights=p["weights"])
            with patch.object(night,"initialize",initialize),patch.object(measure,"initialize",initialize),patch.object(night,"fit",fit_pooled):
                point=night.run(cfg,bank,rows,RetrySchedule)
            parent=OUT/f"size-{p['size']}"/"models/warm"/str(p["step"])
            assert read(HERE/"baselines"/f"{origin}-{SEED}"/"dev/rides.json")==read(parent/"dev/rides.json")
            if point["dev"]>=50:
                night.verify_candidate(cfg,point)
                publish()
                return
            outcomes.append(dict(origin=origin,budget=budget,dev=point["dev"],stage=point["stage"],weights=point["weights"],
                                 commands=point["commands"],updates=point["updates"]))
            publish()
    course.register(OUT/"complete.json",dict(nominations=digest(OUT/"nominations.json"),outcomes=outcomes,control=digest(BASE/"complete.json")))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
