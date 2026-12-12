"""Перенести устойчивость к ориентации в единственную обычную Navigator до онлайн-GRPO."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from consensus_data import ACTOR, OUT, PILOT
import elite_initializer as original
from family_report import publish
from frontier_data import FOLDER
import measure
import night
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, course, digest, read
import repeated_ride_training as positive
from retry_candidates import OUT as BANK
from retry_course import RetrySchedule

ARMS=("single","consensus")
STEPS=(128,512,2048,8192)


def register():
    spec=dict(driver=digest(Path(__file__)),preparer=digest(HERE/"elite_initializer.py"),
              data_plan=digest(OUT/"data-registration.json"),confirmation=digest(PILOT/"selection.json"),
              positive=digest(positive.OUT/"data.json"),positive_check=digest(positive.OUT/"check.json"),
              donor=digest(ACTOR/"weights.pt"),seed=SEED,device="cuda",arms=ARMS,steps=STEPS,batch=96,lr=.0001,T=.25,
              design="Half of each matched batch uses actual rewarded successful moves on the 500 maps of the repeated-ride study, sampling the multiple-trajectory arm. Half uses unique native states visited under the frozen teacher on all 960 training maps. The standard one-view student matches either the original teacher probabilities or the probabilities averaged over the eight equivalent physical views. Same seed, input tensors, sampling, initial weights, Adam and update budgets. Student inference always uses the unmodified single Navigator.",
              objective="Mean categorical cross entropy. Own positive move has its recorded return as weight; teacher target has unit weight. Each half contributes 48 of 96 records. Teacher and student use T=.25; no auxiliary head or inference-time ensemble.",
              transfer="Rank each arm on native40/d32/d16/earlier step. Both go through fresh online GRPO at G4, 16 pooled starts, .000025 and 4096/16384/65536/131072 commands. Compare scores and independent native trajectories of real online checkpoints.")
    course.register(OUT/"training-registration.json",spec)
    return spec


class Joined:
    def __init__(self,left,right,size):
        self.left,self.right,self.size=left,right,size

    def __getitem__(self,indices):
        mask=indices<self.size
        left=self.left[indices[mask]]
        out=np.empty((len(indices),*left.shape[1:]),left.dtype)
        out[mask]=left
        out[~mask]=self.right[indices[~mask]-self.size]
        return out


def load():
    pos,families,lookup=positive.load()
    pupils=read(OUT/"data.json")
    total=pupils["counts"]["states"]
    ix=0
    columns={}
    offsets=[0]
    buckets={}
    by_id={r["task_id"]:r["family"] for r in read(FOLDER/"train.json")["native"]}
    for i,entry in enumerate(pupils["shards"]):
        tid=entry["task"]
        path=OUT/"shards"/(tid+".npz")
        assert entry["sha"]==digest(path)
        end=ix+entry["states"]
        with np.load(path,allow_pickle=False) as shard:
            for name in ("packed_grid","geometry","local","single","consensus"):
                x=shard[name]
                if name not in columns:
                    columns[name]=np.empty((total,*x.shape[1:]),dtype=x.dtype)
                columns[name][ix:end]=x
        offsets.append(end)
        buckets.setdefault(by_id[tid],[]).append(i)
        ix=end
    assert ix==total
    size=len(pos["action"])
    columns["grids"]=positive.PackedGrids(columns.pop("packed_grid"))
    inputs={k:Joined(pos[k],columns[k],size) for k in ("grids","geometry","local")}
    inputs["action"]=np.concatenate((pos["action"].astype(np.int32),8+np.arange(total,dtype=np.int32)))
    inputs["reward"]=np.concatenate((pos["reward"],np.ones(total,dtype=np.float32)))
    targets={k:torch.from_numpy(np.concatenate((np.eye(8,dtype=np.float32),columns[k]))) for k in ARMS}
    tables=dict(positive=(families,lookup),teacher=([v for k,v in sorted(buckets.items())],np.asarray(offsets)),size=size)
    return inputs,targets,tables


def draw(rng,tables,unused):
    a,b=tables["positive"]
    indices=positive.sample(rng,a,b,True)
    families,offsets=tables["teacher"]
    n=len(indices)//2
    family=rng.integers(len(families),size=n)
    parent=np.empty(n,np.int32)
    for i,options in enumerate(families):
        mask=family==i
        parent[mask]=rng.choice(options,int(mask.sum()))
    indices[n:]=tables["size"]+rng.integers(offsets[parent],offsets[parent+1])
    return indices


def cross_entropy(logits,target,weight):
    return (-(logits/.25).log_softmax(1).mul(target).sum(1)*weight).mean()


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    assert (positive.OUT/"complete.json").exists() and torch.cuda.is_available()
    spec=register()
    assert read(OUT/"check.json")["driver"]==spec["driver"]
    inputs,targets,tables=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for budget in STEPS:
        for arm in ARMS:
            root=OUT/arm
            course.register(root/"registration.json",dict(arm=arm,common=digest(OUT/"training-registration.json"),data=digest(OUT/"data.json")))
            table=targets[arm].cuda()
            def loss(logits,ids,weight):
                return cross_entropy(logits,table[ids],weight)
            with patch.object(original,"OUT",root),patch.object(original,"PARENT",ACTOR),patch.object(original,"draw",draw),patch.object(original,"objective",loss):
                p=original.train("warm",budget,inputs,tables,None,held)
            points.append(dict(arm=arm,step=budget,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                             **{b:p["probe"][b]["wins"] for b in ("native","d32","d16")}))
    del inputs,targets,table
    nominees={"view-"+arm:max((p for p in points if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for arm in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    decision=BANK/"decisions/uniform-diagnostic.json"
    initial=measure.initialize
    def parent(p):
        return OUT/p["arm"]/"models/warm"/str(p["step"])
    def initialize(origin,seed):
        learner=initial("grpo",seed)
        p=nominees[origin]
        weights=parent(p)/"weights.pt"
        assert not learner.optim.state and digest(weights)==p["weights"]
        learner.net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
        for group in learner.optim.param_groups:
            group["lr"]=.000025
        return learner
    outcomes=[]
    for budget in positive.ONLINE:
        for origin,p in nominees.items():
            cfg=dict(method="grpo",group=4,origin=origin,course="elite-transfer",seed=SEED,budget=budget,
                     starts_per_batch=WIDTH,learning_rate=.000025,family_bank=digest(FOLDER/"train.json"),
                     selection_file=decision.name,selection_sha=digest(decision),source_weights=p["weights"])
            with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
                point=night.run(cfg,bank,rows,RetrySchedule)
            assert read(HERE/"baselines"/f"{origin}-{SEED}"/"dev/rides.json")==read(parent(p)/"dev/rides.json")
            if point["dev"]>=50:
                night.verify_candidate(cfg,point)
                publish()
                return
            outcomes.append(dict(origin=origin,budget=budget,dev=point["dev"],stage=point["stage"],updates=point["updates"],
                                 commands=point["commands"],weights=point["weights"]))
            publish()
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),nominees=digest(OUT/"nominations.json"),outcomes=outcomes))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        main()
