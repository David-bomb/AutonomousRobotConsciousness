"""Шесть зарегистрированных функций потерь на исходных трудных картах нового лидера."""
from pathlib import Path
import random
from unittest.mock import patch

import torch

from achieved_inventory import OUT as MAPS
from family_report import publish
from frontier_data import FOLDER
from leader_frontier import ACTOR, OUT
import measure
import night
from protocol import HERE, METHODS, SEED, Schedule, course, digest, read

WARM="family28"
FRONT="leader-native-frontier"
UNIFORM="leader-native-uniform"
SHORT=65536
MID=131072
LONG=262144


class NativeFamilySchedule(Schedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        labels=read(OUT/"calibration-result.json")["labels"]
        kinds={"all-native":pools["native"],"recoverable":[r for r in pools["native"] if labels[r["task_id"]]["kind"]=="recoverable"]}
        for band in ("d8","d16","d32"):
            kinds["goal-"+band]=pools["goal-"+band]
        self.strata={}
        for kind,rows in kinds.items():
            groups={}
            for row in rows:
                groups.setdefault(row["family"],[]).append(row["task_id"])
            self.strata[kind]=groups
        self.order=random.Random(f"E103-family28/{seed}")
        self.families={}
        self.members={}

    def begin_block(self,cfg):
        self.front=cfg["course"]==FRONT

    def draw(self,kind):
        families=self.strata[kind]
        if not self.families.get(kind):
            self.families[kind]=self.order.sample(sorted(families),len(families))
        family=self.families[kind].pop()
        key=(kind,family)
        if not self.members.get(key):
            options=sorted(families[family])
            self.members[key]=self.order.sample(options,len(options))
        return self.members[key].pop(),kind

    def next(self):
        turn=self.i
        self.i+=1
        slot=turn%10
        if slot<4 and self.front:
            return self.draw("recoverable")
        if slot in (6,7):
            return self.draw("goal-"+("d8","d16","d32")[(2*(turn//10)+slot-6)%3])
        if slot==8:
            kind=str(1+(turn//10)%5)
            if not self.draws.get(kind):
                self.draws[kind]=self.rng[kind].sample(self.keys[kind],len(self.keys[kind]))
            return self.draws[kind].pop(),kind
        if slot==9 and self.weak:
            tid=self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(tid)
            return tid,"retry"
        return self.draw("all-native")


def register():
    spec=dict(driver=digest(Path(__file__)),calibration=digest(OUT/"calibration-registration.json"),base=digest(HERE/"train-pools.json"),
              native=digest(FOLDER/"train.json"),achieved=digest(MAPS/"train.json"),donor=digest(ACTOR/"weights.pt"),
              method_code=digest(HERE/"objectives.py"),main_check=digest(HERE/"objective-check.json"),methods=METHODS,
              group_sizes=[16,32],short=SHORT,mid=MID,long=LONG,lr=.000025,epochs=2,temperature=.25,seed=SEED,device="cuda",
              curriculum="Each cycle: four recoverable original starts, two uniform native, two attained goals rotating distance bands, one rotating previous skill, one repeat of a training failure. Uniform GRPO replaces the first four with uniform native starts. Family-balanced shuffled decks in each stratum.",
              matrix="For both group sizes, all six original losses from the online 28 donor, additional uniform-start GRPO controls and cold-start directed GRPO. Also cold-start the strongest of the five alternatives at each G. Use original per-method optimizer and population/stock/reward rules.",
              extend="Within each G, strongest warm alternative by dev/stage/lower bumps; compare to both GRPO controls at mid and long if it or directed GRPO reaches 28, or reaches 25 and exceeds uniform GRPO by >=3 at short. If a warm directed candidate exceeds 28, replicate the best candidate and directed GRPO (uniform when the candidate is GRPO) on next seed through its best budget.",
              cost="Frozen 1+8 calibration trips per map charged separately. Each online budget counts full newly executed physical commands. Dev and stage are unchanged one-trip greedy evaluations per map.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    assert (HERE/"achieved-elite/complete.json").exists()
    spec=register()
    calibration=read(OUT/"calibration-result.json")
    if not calibration["eligible"]:
        course.register(OUT/"complete.json",dict(reason="Empirical native frontier too small for the registered curriculum",data=digest(OUT/"calibration-result.json")))
        return
    assert read(OUT/"schedule-check.json")["driver"]==spec["driver"] and torch.cuda.is_available()
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    bank.update({"goal-"+k:v for k,v in read(MAPS/"train.json").items()})
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    old_init=measure.initialize
    def initialize(origin,seed):
        if origin==WARM:
            learner=old_init("grpo",seed)
            learner.net.load_state_dict(torch.load(ACTOR/"weights.pt",map_location="cuda",weights_only=True)["state"])
        else:
            assert origin=="scratch"
            learner=old_init(origin,seed)
        assert not learner.optim.state
        for group in learner.optim.param_groups:
            group["lr"]=spec["lr"]
        return learner
    observations={}
    reached=lambda:(HERE/"verified-target.json").exists()
    def point(method,g,origin,sampler,seed,budget):
        key=(method,g,origin,sampler,seed,budget)
        if key in observations:
            return observations[key]
        cfg=dict(method=method,group=g,origin=origin,course=sampler,seed=seed,budget=budget,learning_rate=spec["lr"],
                 family_bank=spec["native"],achieved_bank=spec["achieved"],frontier=digest(OUT/"calibration-result.json"))
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize):
            p=night.run(cfg,bank,rows,NativeFamilySchedule)
        if origin==WARM:
            assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(ACTOR/"dev/rides.json")
        result=dict(method=method,group=g,origin=origin,sampler=sampler,seed=seed,budget=budget,dev=p["dev"],stage=p["stage"],bumps=p["bumps"],
                    weights=p["weights"],commands=p["commands"],groups=p["groups"],updates=p["updates"])
        observations[key]=result
        if p["dev"]>=50:
            night.verify_candidate(cfg,p)
        publish()
        return result
    def rank(p):
        return p["dev"],p["stage"],-p["bumps"],-p["budget"]
    for g in (16,32):
        for method in METHODS:
            point(method,g,WARM,FRONT,SEED,SHORT)
            if reached(): return
        point("grpo",g,WARM,UNIFORM,SEED,SHORT)
        if reached(): return
        point("grpo",g,"scratch",FRONT,SEED,SHORT)
        if reached(): return
    for g in (16,32):
        strongest=max((v for v in observations.values() if v["group"]==g and v["origin"]==WARM and v["method"]!="grpo"),key=rank)
        alt=strongest["method"]
        point(alt,g,"scratch",FRONT,SEED,SHORT)
        if reached(): return
        control=observations[("grpo",g,WARM,UNIFORM,SEED,SHORT)]
        directed=observations[("grpo",g,WARM,FRONT,SEED,SHORT)]
        top=max(strongest["dev"],directed["dev"])
        if top>=28 or (top>=25 and top-control["dev"]>=3):
            for b in (MID,LONG):
                for method,sampler in ((alt,FRONT),("grpo",FRONT),("grpo",UNIFORM)):
                    point(method,g,WARM,sampler,SEED,b)
                    if reached(): return
    best=max((v for v in observations.values() if v["origin"]==WARM and v["sampler"]==FRONT),key=rank)
    if best["dev"]>28:
        for b in (SHORT,MID,LONG):
            point(best["method"],best["group"],WARM,FRONT,SEED+1,b)
            if reached(): return
            point("grpo",best["group"],WARM,UNIFORM if best["method"]=="grpo" else FRONT,SEED+1,b)
            if reached(): return
            if b==best["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),data=digest(OUT/"calibration-result.json"),
                    outcomes=list(observations.values())))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        from leader_family import main as execute
        execute()
