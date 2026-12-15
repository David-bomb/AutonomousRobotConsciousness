"""Контроль 2×2 по повторяющимся наблюдениям и начальным весам на одних 573 картах."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import elite_initializer as original
from expanded_elite import load
from expanded_elite_data import OUT as BANK
from family_report import publish
from frontier_data import FOLDER
import measure
import night
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, course, digest, read
from retry_candidates import OUT as RETRY
from retry_course import RetrySchedule
from trace_loops import OUT

ARMS=(("raw","cold"),("clean","cold"),("clean","warm"))


def register():
    spec=dict(driver=digest(Path(__file__)),preparer=digest(HERE/"elite_initializer.py"),raw_data=digest(BANK/"data.json"),
              diagnostic=digest(OUT/"result.json"),mask_design=digest(OUT/"data-registration.json"),device="cuda",
              starts=["cold","warm"],data=["unaltered actual success","verified last-exit subsequence"],steps=original.STEPS,
              batch=original.BATCH,lr=.0001,T=.25,seed=SEED,parents=573,source_weights=digest(original.PARENT/"weights.pt"),
              controls="Reuse immutable raw-warm 573 branch. Run raw-cold, clean-cold and clean-warm from their matched initializations. Same family, parent, orientation and time draw algorithm, same eight orientations and Adam budgets. Corrected trajectories retain the physical reward at their actual shorter length.",
              transfer="Rank each preparation arm by native40/d32/d16/lower updates, require native40>=5 or dev>=25. Fresh GRPO G4 in pooled 16 native/skill starts at lr=.000025 for 16384/65536/131072 commands. Compare with existing raw-warm 573 online control. Only genuine online dev receives target credit.")
    course.register(OUT/"training-registration.json",spec)
    return spec


class ChosenColumn:
    def __init__(self,column,indices):
        self.column=column
        self.indices=indices

    def __getitem__(self,indices):
        return self.column[self.indices[indices]]


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    assert (HERE/"leader-family/complete.json").exists() and torch.cuda.is_available()
    spec=register()
    source=read(OUT/"data.json")
    assert source["index"]==digest(OUT/"kept.npz")
    raw,bounds,families,banks=load()
    size=len(banks["old"]+banks["added"])
    assert size==spec["parents"]
    with np.load(OUT/"kept.npz",allow_pickle=False) as data:
        indices=data["indices"]
        clean_bounds=data["bounds"]
        reward=data["reward"]
    clean={k:ChosenColumn(raw[k],indices) for k in ("grids","geometry","local","action")}
    clean["reward"]=reward
    assert clean_bounds[-1]==source["checked_encoded_states"]==len(indices)==len(reward)
    grouping=families(size)
    held=read(FOLDER/"probe.json")
    points=[]
    for budget in original.STEPS:
        for data_name,init in ARMS:
            branch=OUT/(data_name+"-"+init)
            course.register(branch/"registration.json",dict(arm=data_name,init=init,data=digest(OUT/"data.json"),common=digest(OUT/"training-registration.json")))
            dirty=data_name=="raw"
            with patch.object(original,"OUT",branch):
                p=original.train(init,budget,raw if dirty else clean,grouping,bounds if dirty else clean_bounds,held)
            points.append(dict(data_name=data_name,init=init,step=budget,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                               **{b:p["probe"][b]["wins"] for b in ("native","d32","d16")}))
    del raw,clean
    nominees={}
    for kind,init in ARMS:
        p=max((p for p in points if p["data_name"]==kind and p["init"]==init),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"]))
        if p["native"]>=5 or p["dev"]>=25:
            nominees[f"trace-{kind}-{init}"]=p
    course.register(OUT/"nominations.json",dict(candidates=points,nominees=nominees,raw_warm_control=digest(BANK/"nominations.json")))
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    decision=RETRY/"decisions/uniform-diagnostic.json"
    saved=measure.initialize
    def initial(p):
        return OUT/(p["data_name"]+"-"+p["init"])/"models"/p["init"]/str(p["step"])
    def initialize(origin,seed):
        learner=saved("grpo",seed)
        p=nominees[origin]
        weights=initial(p)/"weights.pt"
        assert not learner.optim.state and digest(weights)==p["weights"]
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
            with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
                point=night.run(cfg,bank,rows,RetrySchedule)
            assert read(HERE/"baselines"/f"{origin}-{SEED}"/"dev/rides.json")==read(initial(p)/"dev/rides.json")
            if point["dev"]>=50:
                night.verify_candidate(cfg,point)
                publish()
                return
            outcomes.append(dict(origin=origin,budget=budget,dev=point["dev"],stage=point["stage"],commands=point["commands"],
                                 updates=point["updates"],weights=point["weights"]))
            publish()
    course.register(OUT/"complete.json",dict(nominations=digest(OUT/"nominations.json"),outcomes=outcomes,raw_warm_control=digest(BANK/"complete.json")))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
