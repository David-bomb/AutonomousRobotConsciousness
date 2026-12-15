"""Парное длительное онлайн-обучение с одновременным повторением собственных успешных действий."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from achieved_inventory import OUT as GOALS
from family_report import publish
from frontier_data import FOLDER
from leader_family import FRONT, NativeFamilySchedule
from leader_frontier import ACTOR, OUT as LABELS
import measure
import night
import pooled_groups
from protocol import HERE, SEED, course, digest, read
import repeated_ride_training as positive

OUT=HERE/"online-positive-replay"
WARM="grpo28-positive-control"
ARMS={"native-long-control":0., "native-long-replay010":.1, "native-long-replay050":.5}
SHORT=(32768,131072,262144)
LONG=(524288,1048576)


class SharedSchedule(NativeFamilySchedule):
    def begin_block(self,cfg):
        super().begin_block(dict(cfg,course=FRONT))


def register():
    proof=read(ACTOR/"dev-native-cpu-replay.json")
    assert proof["dev"]==28 and proof["weights"]==digest(ACTOR/"weights.pt")
    spec=dict(driver=digest(Path(__file__)),warm=proof["weights"],positive=digest(positive.OUT/"data.json"),
              data_check=digest(positive.OUT/"check.json"),calibration=digest(LABELS/"calibration-result.json"),
              schedule=digest(LABELS/"schedule-check.json"),grpo=digest(HERE/"pooled_groups.py"),
              seed=SEED,weights=ARMS,short=SHORT,long=LONG,device="cuda",G=4,starts=16,lr=.000025,epochs=2,
              design="Same directed native curriculum, warming all three branches from the true online 28 with fresh Adam. Zero coefficient is the original pooled GRPO, with no auxiliary gradient. Other arms apply the unchanged physical rewards and online trajectory-weighted clipped GRPO plus lambda times return-weighted categorical cross entropy on 48 moves from the original native successful rollouts of the frozen parent. The two gradient contributions are summed before one common clipping and Adam step; no optimizer step or bank is reset between budgets.",
              sampling="Offline examples use the checked multiple-route bank with 500 original native maps, up to 4 distinct real successes per map. Draw independently of the online policy RNG, keyed to seed and the absolute optimizer step. Log the number of replayed training moves separately from the fresh native commands. No demonstration, auxiliary memory or modified policy at inference.",
              extension="At 262144 select the stronger replay coefficient by the latest dev, stage, then lower bumps. Continue the winner and original GRPO control through 524288 and 1048576 even if early budgets plateau. Evaluate a cold initialization for the chosen coefficient at 32768, 131072 and 262144. If the best warm branch exceeds its 28 parent, confirm its best budget with a fresh seed and matched control. Stop on first independently reproduced native dev>=50.")
    course.register(OUT/"registration.json",spec)
    return spec


def add_replay(learner,data,families,lookup,seed,coefficient):
    rng=np.random.default_rng([seed,learner.updates,103])
    ids=positive.sample(rng,families,lookup,True)[:48]
    device=next(learner.net.parameters()).device
    states=tuple(torch.as_tensor(data[k][ids],device=device,dtype=t) for k,t in
                 (("grids",torch.uint8),("geometry",torch.long),("local",torch.float32)))
    actions=torch.as_tensor(data["action"][ids],device=device,dtype=torch.long)
    rewards=torch.as_tensor(data["reward"][ids],device=device,dtype=torch.float32)
    scores=learner.net(*states)/.25
    replay_loss=(F.cross_entropy(scores,actions,reduction="none")*rewards).mean()
    (coefficient*replay_loss).backward()
    return float(replay_loss.detach())


def fitter(data,families,lookup,cfg):
    lam=cfg["replay_coefficient"]
    if lam==0.:
        return pooled_groups.fit_pooled
    update=pooled_groups.update
    def fit(learner,paths,adv,method):
        before=learner.updates
        replay_losses=[]
        def combined_update(active):
            replay_losses.append(add_replay(active,data,families,lookup,cfg["seed"],lam))
            return update(active)
        with patch.object(pooled_groups,"update",combined_update):
            stats=pooled_groups.fit_pooled(learner,paths,adv,method)
        assert learner.updates-before==len(stats)==len(replay_losses)
        summary=dict(before=before,after=learner.updates,online_groups=len(paths)//4,positive_examples=48*len(stats),
                     mean_grpo=sum(s[0] for s in stats)/len(stats),mean_positive=sum(replay_losses)/len(stats),coefficient=lam)
        course.register(HERE/"runs"/night.key(cfg)/"replay-cost"/f"{learner.updates:07d}.json",summary)
        return [(s[0]+lam*l,s[1],s[2]) for s,l in zip(stats,replay_losses,strict=True)]
    return fit


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    assert (HERE/"consensus-student/complete.json").exists() and torch.cuda.is_available()
    spec=register()
    assert read(OUT/"check.json")["driver"]==spec["driver"]
    data,families,lookup=positive.load()
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    bank.update({"goal-"+k:v for k,v in read(GOALS/"train.json").items()})
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    old_init=measure.initialize
    def initialize(origin,seed):
        learner=old_init("scratch" if origin=="scratch" else "grpo",seed)
        if origin!= "scratch":
            assert origin==WARM
            learner.net.load_state_dict(torch.load(ACTOR/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups:
            g["lr"]=spec["lr"]
        return learner
    outcomes={}
    def point(arm,origin,seed,b):
        k=(arm,origin,seed,b)
        if k not in outcomes:
            cfg=dict(method="grpo",origin=origin,course=arm,group=4,seed=seed,budget=b,starts_per_batch=16,
                     learning_rate=spec["lr"],replay_coefficient=ARMS[arm],positive_data=spec["positive"],
                     family_bank=digest(FOLDER/"train.json"),achieved_bank=digest(GOALS/"train.json"),
                     frontier=spec["calibration"],objective="clipped GRPO + return-weighted own-action CE" if ARMS[arm] else "clipped GRPO")
            with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fitter(data,families,lookup,cfg)):
                p=night.run(cfg,bank,rows,SharedSchedule)
            assert p["updates"]==2*p["groups"]
            if origin==WARM:
                assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(ACTOR/"dev/rides.json")
            outcomes[k]=dict(arm=arm,origin=origin,seed=seed,budget=b,dev=p["dev"],stage=p["stage"],bumps=p["bumps"],
                             weights=p["weights"],commands=p["commands"],updates=p["updates"],positive_examples=48*p["updates"] if ARMS[arm] else 0)
            if p["dev"]>=50:
                night.verify_candidate(cfg,p)
            publish()
        return outcomes[k]
    def rank(p):
        return p["dev"],p["stage"],-p["bumps"],-p["budget"]
    reached=lambda:(HERE/"verified-target.json").exists()
    control=next(iter(ARMS))
    for b in SHORT:
        for arm in ARMS:
            point(arm,WARM,SEED,b)
            if reached(): return
    winner=max((p for p in outcomes.values() if ARMS[p["arm"]] and p["budget"]==SHORT[-1]),key=rank)["arm"]
    course.register(OUT/"selection.json",dict(winner=winner,at_budget=SHORT[-1],scores=list(outcomes.values())))
    for b in LONG:
        for arm in (control,winner):
            point(arm,WARM,SEED,b)
            if reached(): return
    for b in SHORT:
        point(winner,"scratch",SEED,b)
        if reached(): return
    best=max((p for p in outcomes.values() if p["origin"]==WARM),key=rank)
    if best["dev"]>28:
        for b in SHORT+LONG:
            for arm in dict.fromkeys((best["arm"],control if best["arm"]!=control else winner)):
                point(arm,WARM,SEED+1,b)
                if reached(): return
            if b==best["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=list(outcomes.values())))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--register"]:
        register()
    else:
        from online_positive_replay import main as execute
        execute()
