"""Онлайн-GRPO на паре достигнутых финишей и адаптивная дальность по отложенным картам."""
from collections import Counter
from pathlib import Path
import pickle
import random
from unittest.mock import patch

import torch

from archive_achieved_peak import PARENT
from family_report import publish
from frontier_data import FOLDER
from long_achieved_data import OUT
import measure
import night
from policy_impl import Navigator
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, Schedule, course, digest, read
from retry_candidates import rides

WARM="achieved34-distances"
ARMS=("near","far","adaptive")
BUDGETS=(16384,65536,131072,262144)


class PairedDistanceSchedule(Schedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        self.pairs=read(OUT/"pairs.json")["train"]
        self.draw_rng=random.Random(f"E103-own-distance/{seed}")
        self.families={"paired":{},"native":{}}
        for row in pools["native"]:
            tid=row["task_id"]
            self.families["native"].setdefault(row["family"],[]).append(tid)
            if tid in self.pairs:
                self.families["paired"].setdefault(row["family"],[]).append(tid)
        self.fdeck={}
        self.mdeck={}
        self.far=0

    def begin_block(self,cfg):
        self.far=cfg["far_per_six"]
        assert self.far in (0,3,5,6)

    def deal(self,kind):
        fam=self.families[kind]
        if not self.fdeck.get(kind):
            self.fdeck[kind]=self.draw_rng.sample(sorted(fam),len(fam))
        f=self.fdeck[kind].pop()
        key=kind,f
        if not self.mdeck.get(key):
            self.mdeck[key]=self.draw_rng.sample(sorted(fam[f]),len(fam[f]))
        return self.mdeck[key].pop()

    def next(self):
        turn=self.i
        self.i+=1
        slot=turn%10
        if slot<6:
            tid=self.deal("paired")
            band="far" if (slot*5+turn//10)%6<self.far else "near"
            return self.pairs[tid][band],band
        if slot==8:
            kind=str(1+(turn//10)%5)
            if not self.draws.get(kind): self.draws[kind]=self.rng[kind].sample(self.keys[kind],len(self.keys[kind]))
            return self.draws[kind].pop(),kind
        if slot==9 and self.weak:
            task=self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(task)
            return task,"retry"
        return self.deal("native"),"native"


def register():
    proof=read(PARENT/"dev-native-cpu-replay.json")
    assert proof["dev"]==34 and proof["weights"]==digest(PARENT/"weights.pt")
    pairs=read(OUT/"pairs.json")
    spec=dict(driver=digest(Path(__file__)),inventory=digest(OUT/"inventory.json"),pairs=digest(OUT/"pairs.json"),
              train=pairs["training_bank"],probe=pairs["probe_bank"],held_parents=len(pairs["probe"]),native=digest(FOLDER/"train.json"),
              source=proof["weights"],seed=SEED,device="cuda",G=4,starts=16,T=.25,epochs=2,lr=.000025,budgets=BUDGETS,
              design="Same 442 original matched training parents and shuffled family decks. In each cycle six reached goals, two native goals, one earlier skill, one repeat of an observed failure (or native). Three warm branches from independently verified online34 with fresh Adam. Controls always draw near (17..32) or far (33..96); adaptive begins near. After each block use separate frozen holdout pairs: if near rate >=60%, next block uses 3 of 6 far or 5 when far rate >=55%; if near rate <40%, return to all near; otherwise retain current mix. All physical stock and reward rules retained, single frozen greedy native dev.",
              extension="Train three warm arms to all four budgets, unless native dev reaches 50. Train the strongest course by latest dev/stage/lower bumps from scratch through 131072. If any warm result beats its 34 parent, compare the best warm course to near (far for a near winner) on an independent seed through its best budget.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def bank():
    pools=read(HERE/"train-pools.json")
    pools.update(read(FOLDER/"train.json"))
    pools.update({"reached-"+k:v for k,v in read(OUT/"train.json").items()})
    return pools


def check():
    spec=register()
    pool=bank()
    pairs=read(OUT/"pairs.json")["train"]
    reverse={tid:p for p,both in pairs.items() for tid in both.values()}
    held={v for p in read(OUT/"pairs.json")["probe"].values() for v in p.values()}
    rows={r["task_id"]:r for group in pool.values() for r in group}
    assert held.isdisjoint(rows)
    schedules=[PairedDistanceSchedule(pool,SEED) for _ in range(3)]
    for s,k in zip(schedules,(0,3,6),strict=True): s.begin_block({"far_per_six":k})
    totals=[Counter() for s in schedules]
    restored=None
    for i in range(4000):
        if i==2000: restored=pickle.loads(pickle.dumps(schedules))
        draws=[s.next() for s in schedules]
        if restored is not None: assert draws==[s.next() for s in restored]
        if i%10<6: assert len({reverse[t] for t,k in draws})==1
        if i%10 in (6,7,8): assert len(set(draws))==1
        for j,(t,k) in enumerate(draws):
            totals[j][k]+=1
            assert "train" in rows[t]["name"] and t not in held
            if i%3==0:
                schedules[j].weak.add(t)
                if restored is not None: restored[j].weak.add(t)
    assert [c["far"] for c in totals]==[0,1200,2400]
    course.register(OUT/"schedule-check.json",dict(driver=spec["driver"],counts=totals,matched_starts=2400,resumed=2000))
    print("Distance course train parents",len(pairs),"held",spec["held_parents"],flush=True)


def probe(folder):
    receipt=folder/"reached-distance-probe.json"
    weights=folder/"weights.pt"
    if receipt.exists():
        r=read(receipt)
        assert r["weights"]==digest(weights) and r["bank"]==digest(OUT/"probe.json")
        return r["scores"]
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    scores={}
    for band,rows in read(OUT/"probe.json").items():
        r=rides(net,rows,0.,SEED)
        assert len(rows)==len(r) and all(t["name"]==m["name"] for t,m in zip(r,rows,strict=True))
        course.register(folder/("reached-distance-"+band+".json"),r)
        scores[band]=dict(wins=sum(x["success"] for x in r),n=len(r))
    course.register(receipt,dict(weights=digest(weights),bank=digest(OUT/"probe.json"),scores=scores))
    return scores


def next_mix(previous,scores):
    near=scores["near"]["wins"]/scores["near"]["n"]
    far=scores["far"]["wins"]/scores["far"]["n"]
    if near>=.60: return 5 if far>=.55 else 3
    return 0 if near<.40 else previous


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert read(OUT/"schedule-check.json")["driver"]==spec["driver"] and torch.cuda.is_available()
    torch.set_num_threads(1)
    pool=bank()
    rows={r["task_id"]:r for group in pool.values() for r in group}
    initial=measure.initialize
    def initialize(origin,seed):
        learner=initial("scratch" if origin=="scratch" else "grpo",seed)
        if origin!= "scratch":
            assert origin==WARM
            learner.net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups: g["lr"]=spec["lr"]
        return learner
    track={}
    points=[]
    def point(a,origin,seed,b):
        key=(a,origin,seed)
        nfar=track.get(key,6 if a=="far" else 0)
        cfg=dict(method="grpo",origin=origin,course="long-achieved-"+a,seed=seed,group=4,budget=b,
                 starts_per_batch=WIDTH,learning_rate=spec["lr"],far_per_six=nfar,family_bank=spec["native"],
                 long_achieved_bank=spec["train"],source_weights="scratch" if origin=="scratch" else spec["source"])
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
            result=night.run(cfg,pool,rows,PairedDistanceSchedule)
        if origin==WARM: assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
        if result["dev"]>=50:
            night.verify_candidate(cfg,result)
            publish()
            return
        scores=probe(HERE/"runs"/night.key(cfg)/str(b))
        if a=="adaptive": track[key]=next_mix(nfar,scores)
        points.append(dict(course=a,seed=seed,origin=origin,budget=b,far_per_six=nfar,held=scores,dev=result["dev"],
                           stage=result["stage"],bumps=result["bumps"],weights=result["weights"],commands=result["commands"],updates=result["updates"]))
        publish()
    stopped=lambda:(HERE/"verified-target.json").exists()
    rank=lambda r:(r["dev"],r["stage"],-r["bumps"],-r["budget"])
    for b in BUDGETS:
        for a in ARMS:
            point(a,WARM,SEED,b)
            if stopped(): return
    latest=max((r for r in points if r["budget"]==BUDGETS[-1]),key=rank)
    best=max(points,key=rank)
    for b in BUDGETS[:-1]:
        point(latest["course"],"scratch",SEED,b)
        if stopped(): return
    if best["dev"]>34:
        for b in BUDGETS:
            for a in (best["course"],"far" if best["course"]=="near" else "near"):
                point(a,WARM,SEED+1,b)
                if stopped(): return
            if b==best["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=points))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else:
        from long_achieved_course import main as execute
        execute()
