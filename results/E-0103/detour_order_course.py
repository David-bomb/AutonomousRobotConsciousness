"""Порядок предъявления пар равной длины с разной необходимостью отойти от цели."""
from collections import Counter
from pathlib import Path
import pickle
import random
from unittest.mock import patch

import torch

from archive_achieved_peak import PARENT
from detour_varied_goals import OUT
from frontier_data import FOLDER, shape
import measure
import night
from family_report import publish
from policy_impl import Navigator
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, Schedule, course, digest, read
from retry_candidates import rides

WARM="achieved34-detour-order"
ARMS=("interleaved","blocked","flat")
BUDGETS=(16384,65536,131072,262144)


class DetourSchedule(Schedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        self.pairs=read(OUT/"pairs.json")["parents"]["train"]
        self.families={"paired":{},"native":{}}
        for row in pools["native"]:
            tid=row["task_id"]
            self.families["native"].setdefault(row["family"],[]).append(tid)
            if tid in self.pairs:
                self.families["paired"].setdefault(row["family"],[]).append(tid)
        self.families["fallback"]=self.families["native"]
        self.draw_rng={k:random.Random(f"E103-detour/{seed}/{k}") for k in self.families}
        self.fdeck={}
        self.mdeck={}
        self.batch=[]
        self.mode=None

    def deal(self,kind):
        rng=self.draw_rng[kind]
        families=self.families[kind]
        if not self.fdeck.get(kind):
            self.fdeck[kind]=rng.sample(sorted(families),len(families))
        family=self.fdeck[kind].pop()
        key=kind,family
        if not self.mdeck.get(key):
            parents=sorted(families[family])
            self.mdeck[key]=rng.sample(parents,len(parents))
        return self.mdeck[key].pop()

    def begin_block(self,cfg):
        assert self.mode in (None,cfg["order"]) and cfg["order"] in ARMS
        self.mode=cfg["order"]

    def next(self):
        turn=self.i
        self.i+=1
        slot=turn%10
        if slot<6:
            if not self.batch:
                parents=[self.deal("paired") for _ in range(16)]
                bands=("flat","flat") if self.mode=="flat" else ("flat","outward")
                if self.mode=="blocked":
                    draws=[(tid,band) for band in bands for tid in parents]
                else:
                    draws=[(tid,band) for tid in parents for band in bands]
                self.batch=list(reversed(draws))
            tid,band=self.batch.pop()
            return self.pairs[tid][band],band
        if slot==8:
            kind=str(1+(turn//10)%5)
            if not self.draws.get(kind):
                self.draws[kind]=self.rng[kind].sample(self.keys[kind],len(self.keys[kind]))
            return self.draws[kind].pop(),kind
        if slot==9 and self.weak:
            tid=self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(tid)
            return tid,"retry"
        return self.deal("fallback" if slot==9 else "native"),"native"


def register():
    pairs=read(OUT/"pairs.json")
    assert read(OUT/"baseline-result.json")["eligible"]
    proof=read(PARENT/"dev-native-cpu-replay.json")
    assert proof["dev"]==34 and proof["weights"]==digest(PARENT/"weights.pt")
    spec=dict(driver=digest(Path(__file__)),baseline=digest(OUT/"baseline-result.json"),pairs=digest(OUT/"pairs.json"),
              train=pairs["train"],held=pairs["probe"],native=digest(FOLDER/"train.json"),donor=proof["weights"],
              seed=SEED,device="cuda",group=4,starts=WIDTH,lr=.000025,epochs=2,temperature=.25,budgets=BUDGETS,
              design="One frozen warm donor and fresh Adam. Every ten groups draw six matched tasks, two native, one earlier skill, one repeat of an observed failure or native. For every 16 family-balanced paired parent draws, alternate flat/outward from the same parent or present all flat before all corresponding outward. A third control presents the flat version twice. In all three arms the 32 targeted starts cover the same multiset of parent geometries. Physical budgets can cut a block early. Report realized exposure, finish return, and separate flat/outward greedy results on the 29 held geometries. Only one ordinary greedy Navigator on native fixed dev100 counts.",
              promotion="Complete all three warm budgets through 131072. Continue the highest native dev arm at 131072 and the flat control (interleaved if flat wins) to 262144. Run the best mixed schedule at 131072 from scratch at 16384, 65536, 131072. If the best warm result exceeds 34, repeat its arm and the flat control (interleaved for flat winner) at seed+1 through its peak budget. Stop on independently verified native dev >=50.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def bank():
    pools=read(HERE/"train-pools.json")
    pools.update(read(FOLDER/"train.json"))
    pools.update({"detour-"+k:v for k,v in read(OUT/"train.json").items()})
    return pools


def check():
    spec=register()
    pool=bank()
    pairs=read(OUT/"pairs.json")["parents"]
    held=read(OUT/"probe.json")
    fixed={shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev")}
    train_shapes={shape(r["grid"]) for b in ("flat","outward") for r in pool["detour-"+b]}
    held_shapes={shape(r["grid"]) for b in held.values() for r in b}
    assert len(train_shapes)==607 and len(held_shapes)==29 and train_shapes.isdisjoint(held_shapes|fixed) and held_shapes.isdisjoint(fixed)
    reverse={tid:p for p,b in pairs["train"].items() for tid in b.values()}
    schedules=[DetourSchedule(pool,SEED) for a in ARMS]
    for s,a in zip(schedules,ARMS,strict=True): s.begin_block({"order":a})
    blocks=[[] for a in ARMS]
    copied=None
    for i in range(3200):
        if i==1600: copied=pickle.loads(pickle.dumps(schedules))
        draws=[s.next() for s in schedules]
        if copied:
            assert draws==[s.next() for s in copied]
        if i%10<6:
            for block,(task,kind) in zip(blocks,draws,strict=True):
                assert pairs["train"][reverse[task]][kind]==task
                block.append((reverse[task],kind))
            if len(blocks[0])==32:
                left,right,flat=blocks
                assert Counter(left)==Counter(right) and Counter(p for p,_ in left)==Counter(p for p,_ in flat)
                assert [k for p,k in left]==["flat","outward"]*16 and [k for p,k in right]==["flat"]*16+["outward"]*16
                assert all(k=="flat" for p,k in flat)
                for block in blocks: block.clear()
        elif i%10<9:
            assert len(set(draws))==1
        for j,(s,(tid,_)) in enumerate(zip(schedules,draws,strict=True)):
            if j<2 and i%(j+2)==0:
                s.weak.add(tid)
                if copied: copied[j].weak.add(tid)
    assert not any(blocks)
    course.register(OUT/"schedule-check.json",dict(driver=spec["driver"],train=len(train_shapes),held=len(held_shapes),matched_groups=1920,restored=1600))
    print("Validated 60 decks of 32 paired starts, 1600 restored draws",flush=True)


def held_scores(folder):
    receipt=folder/"detour-held.json"
    weight=folder/"weights.pt"
    if not receipt.exists():
        net=Navigator().eval()
        net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["state"])
        scores={}
        for band,rows in read(OUT/"probe.json").items():
            records=rides(net,rows,0.,SEED)
            assert len(records)==len(rows)==29 and all(r["name"]==m["name"] for r,m in zip(records,rows,strict=True))
            course.register(folder/("detour-held-"+band+".json"),records)
            scores[band]=sum(r["success"] for r in records)
        course.register(receipt,dict(weights=digest(weight),bank=digest(OUT/"probe.json"),n=29,scores=scores))
    record=read(receipt)
    assert record["weights"]==digest(weight) and record["bank"]==digest(OUT/"probe.json")
    return record["scores"]


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert torch.cuda.is_available() and spec["driver"]==read(OUT/"schedule-check.json")["driver"]
    torch.set_num_threads(1)
    pool=bank()
    rows={r["task_id"]:r for group in pool.values() for r in group}
    init=measure.initialize
    def initialize(origin,seed):
        assert origin in ("scratch",WARM)
        learner=init("scratch" if origin=="scratch" else "grpo",seed)
        if origin==WARM:
            learner.net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups: g["lr"]=spec["lr"]
        return learner
    results=[]
    def point(a,origin,seed,b):
        cfg=dict(method="grpo",group=4,origin=origin,course="detour-order-"+a,seed=seed,budget=b,order=a,
                 starts_per_batch=WIDTH,learning_rate=spec["lr"],family_bank=spec["native"],detour_bank=spec["train"],
                 source_weights=spec["donor"] if origin==WARM else "scratch")
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
            s=night.run(cfg,pool,rows,DetourSchedule)
        if origin==WARM: assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
        if s["dev"]>=50:
            night.verify_candidate(cfg,s)
            publish()
            return True
        assert s["updates"]==2*s["groups"]
        folder=HERE/"runs"/night.key(cfg)/str(b)
        results.append(dict(arm=a,origin=origin,seed=seed,budget=b,held=held_scores(folder),dev=s["dev"],stage=s["stage"],
                            bumps=s["bumps"],commands=s["commands"],weights=s["weights"]))
        publish()
        return False
    rank=lambda r:(r["dev"],r["stage"],-r["bumps"],-r["budget"])
    for b in BUDGETS[:-1]:
        for a in ARMS:
            if point(a,WARM,SEED,b): return
    mid=[r for r in results if r["budget"]==131072]
    winner=max(mid,key=rank)["arm"]
    for a in (winner,"interleaved" if winner=="flat" else "flat"):
        if point(a,WARM,SEED,BUDGETS[-1]): return
    best=max(results,key=rank)
    mixed=max((r for r in mid if r["arm"]!="flat"),key=rank)["arm"]
    for b in BUDGETS[:-1]:
        if point(mixed,"scratch",SEED,b): return
    if best["dev"]>34:
        for b in BUDGETS:
            for a in (best["arm"],"interleaved" if best["arm"]=="flat" else "flat"):
                if point(a,WARM,SEED+1,b): return
            if b==best["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else:
        from detour_order_course import main as execute
        execute()
