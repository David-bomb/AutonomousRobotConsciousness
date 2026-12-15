"""Онлайн-обучение на достигнутых финишах с обязательным сервисным объездом."""
from collections import Counter
from pathlib import Path
import pickle
import random
from unittest.mock import patch
import torch

from archive_achieved_peak import PARENT
from detour_order_course import DetourSchedule
from family_report import publish, service_goal_tasks
from frontier_data import FOLDER, shape
import measure
import night
from policy_impl import Navigator
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, Schedule, course, digest, read
from retry_candidates import rides
from service_goal_holdout import OUT

WARM="achieved34-service-goals"
ARMS=("adaptive","hard","safe")
BUDGETS=(16384,65536,131072,262144)


class ServiceSchedule(Schedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        self.pairs=read(OUT/"pairs.json")["train_pairs"]
        self.families={"paired":{},"native":{}}
        for r in pools["native"]:
            tid=r["task_id"]
            self.families["native"].setdefault(r["family"],[]).append(tid)
            if tid in self.pairs: self.families["paired"].setdefault(r["family"],[]).append(tid)
        self.families["fallback"]=self.families["native"]
        self.draw_rng={k:random.Random(f"E103-service-pairs/{seed}/{k}") for k in self.families}
        self.pair_rng=random.Random(f"E103-service-pair-index/{seed}")
        self.fdeck={}
        self.mdeck={}
        self.hard=0

    deal=DetourSchedule.deal

    def begin_block(self,cfg):
        self.hard=cfg["hard_per_six"]
        assert self.hard in (0,1,3,5,6)

    def next(self):
        turn=self.i
        self.i+=1
        slot=turn%10
        if slot<6:
            tid=self.deal("paired")
            pair=self.pair_rng.choice(self.pairs[tid])
            k="hard" if (5*slot+turn//10)%6<self.hard else "safe"
            return pair[k],k
        if slot==8:
            kind=str(1+(turn//10)%5)
            if not self.draws.get(kind): self.draws[kind]=self.rng[kind].sample(self.keys[kind],len(self.keys[kind]))
            return self.draws[kind].pop(),kind
        if slot==9 and self.weak:
            t=self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(t)
            return t,"retry"
        return self.deal("fallback" if slot==9 else "native"),"native"


def register():
    base=read(OUT/"baseline-result.json")
    assert base["eligible"] and read(PARENT/"dev-native-cpu-replay.json")["dev"]==34
    p=read(OUT/"pairs.json")
    spec=dict(driver=digest(Path(__file__)),baseline=digest(OUT/"baseline-result.json"),pairs=digest(OUT/"pairs.json"),
              train=p["train"],held=p["probe"],native=digest(FOLDER/"train.json"),donor=digest(PARENT/"weights.pt"),
              device="cuda",seed=SEED,T=.25,G=4,starts=WIDTH,epochs=2,lr=.000025,budgets=BUDGETS,
              design="Same family-balanced draws from the 78 training parents and 140 matched service-required pairs. In ten starts use six paired targets, two original goals, one earlier skill and one repeat of an observed failure or native fallback. Fixed arms use all safe-geodesic or all mandatory-detour tasks. Adaptive starts 3 hard of 6; after each frozen block use only the 17 independent held geometries: if safe wins >=8 use 5 hard if hard wins <= safe, otherwise 3. If safe wins <=3 use 1 hard; retain the fraction otherwise. Holdout comes from unseen geometries and no donor behavior was used to choose those goals. Same G4 pooled native GRPO, no privileged observations, no synthetic rewards. Compare each warm arm through 131072, then top at 131072 and safe control (adaptive if safe wins) to 262144. Stronger non-safe course from scratch through 131072. If a warm point surpasses 34, repeat its arm with safe (adaptive if safe wins) to its best budget at seed+1.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def bank(sha):
    p=read(HERE/"train-pools.json")
    p.update(read(FOLDER/"train.json"))
    p.update(service_goal_tasks(sha))
    return p


def check():
    spec=register()
    pool=bank(spec["train"])
    p=read(OUT/"pairs.json")
    valid={v:(t,i) for t,ps in p["train_pairs"].items() for i,q in enumerate(ps) for v in q.values()}
    held=read(OUT/"probe.json")
    shapes={shape(r["grid"]) for k in ("safe","hard") for r in pool["service-goal-"+k]}
    hs={shape(r["grid"]) for rows in held.values() for r in rows}
    fixed={shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev")}
    assert len(shapes)==78 and len(hs)==17 and shapes.isdisjoint(hs|fixed) and hs.isdisjoint(fixed)
    schedules=[ServiceSchedule(pool,SEED) for _ in ARMS]
    for s,n in zip(schedules,(3,6,0),strict=True): s.begin_block({"hard_per_six":n})
    counts=[Counter() for s in schedules]
    restored=None
    for i in range(3000):
        if i==1500: restored=pickle.loads(pickle.dumps(schedules))
        moves=[s.next() for s in schedules]
        if restored: assert [s.next() for s in restored]==moves
        if i%10<6: assert len({valid[t] for t,k in moves})==1
        elif i%10<9: assert len(set(moves))==1
        for j,(s,(t,k)) in enumerate(zip(schedules,moves,strict=True)):
            counts[j][k]+=1
            if j<2 and i%(2+j)==0:
                s.weak.add(t)
                if restored: restored[j].weak.add(t)
    assert [c["hard"] for c in counts]==[900,1800,0]
    from verify_series import service_goal_tasks as audit_resolver
    assert {r["task_id"] for group in audit_resolver(spec["train"]).values() for r in group}==valid.keys()
    try: audit_resolver("0"*64)
    except AssertionError: pass
    else: raise AssertionError("Wrong service bank hash accepted")
    course.register(OUT/"schedule-check.json",dict(code=spec["driver"],train_maps=len(shapes),held_maps=len(hs),paired_draws=1800,
                    resumed_draws=1500,hard_counts=[c["hard"] for c in counts],registered_train_ids=len(valid)))
    print("Physical service curriculum validated",len(valid),len(hs),flush=True)


def probe(folder):
    path=folder/"service-goal-probe.json"
    weight=folder/"weights.pt"
    if not path.exists():
        net=Navigator().eval()
        net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["state"])
        scores={}
        for k,rows in read(OUT/"probe.json").items():
            r=rides(net,rows,0.,SEED)
            assert [x["name"] for x in rows]==[x["name"] for x in r] and len(r)==17
            scores[k]=sum(x["success"] for x in r)
            course.register(folder/("held-service-"+k+".json"),r)
        course.register(path,dict(weights=digest(weight),bank=digest(OUT/"probe.json"),n=17,scores=scores))
    r=read(path)
    assert r["weights"]==digest(weight) and r["bank"]==digest(OUT/"probe.json")
    return r["scores"]


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert torch.cuda.is_available() and spec["driver"]==read(OUT/"schedule-check.json")["code"]
    torch.set_num_threads(1)
    pool=bank(spec["train"])
    rows={r["task_id"]:r for vs in pool.values() for r in vs}
    init=measure.initialize
    def initialize(origin,seed):
        assert origin in (WARM,"scratch")
        learner=init("scratch" if origin=="scratch" else "grpo",seed)
        if origin==WARM: learner.net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups: g["lr"]=spec["lr"]
        return learner
    mixes={}
    results=[]
    def point(a,origin,seed,b):
        mix=mixes.get((a,origin,seed),{"adaptive":3,"hard":6,"safe":0}[a])
        cfg=dict(method="grpo",origin=origin,course="service-reached-"+a,seed=seed,group=4,budget=b,starts_per_batch=WIDTH,
                 hard_per_six=mix,learning_rate=spec["lr"],family_bank=spec["native"],service_goal_bank=spec["train"],
                 source_weights=spec["donor"] if origin==WARM else "scratch")
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
            r=night.run(cfg,pool,rows,ServiceSchedule)
        if origin==WARM: assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
        if r["dev"]>=50:
            night.verify_candidate(cfg,r)
            publish()
            return True
        assert r["updates"]==2*r["groups"]
        scores=probe(HERE/"runs"/night.key(cfg)/str(b))
        if a=="adaptive":
            new=mix
            if scores["safe"]>=8: new=5 if scores["hard"]<=scores["safe"] else 3
            elif scores["safe"]<=3: new=1
            mixes[a,origin,seed]=new
        results.append(dict(arm=a,origin=origin,seed=seed,budget=b,hard_per_six=mix,held=scores,dev=r["dev"],
                            stage=r["stage"],bumps=r["bumps"],commands=r["commands"],weights=r["weights"]))
        publish()
        return False
    rank=lambda r:(r["dev"],r["stage"],-r["bumps"],-r["budget"])
    for b in BUDGETS[:-1]:
        for a in ARMS:
            if point(a,WARM,SEED,b): return
    mid=[r for r in results if r["budget"]==131072]
    best=max(mid,key=rank)["arm"]
    for a in (best,"safe" if best!="safe" else "adaptive"):
        if point(a,WARM,SEED,BUDGETS[-1]): return
    peak=max(results,key=rank)
    cold=max((r for r in mid if r["arm"]!="safe"),key=rank)["arm"]
    for b in BUDGETS[:-1]:
        if point(cold,"scratch",SEED,b): return
    if peak["dev"]>34:
        for b in BUDGETS:
            for a in (peak["arm"],"safe" if peak["arm"]!="safe" else "adaptive"):
                if point(a,WARM,SEED+1,b): return
            if b==peak["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else:
        from service_goal_course import main as execute
        execute()
