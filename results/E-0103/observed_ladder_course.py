"""Сравнить равномерную подачу и продвижение по каждой геометрии при общем настоящем B."""
from collections import Counter
from pathlib import Path
import pickle
import random
from unittest.mock import patch
import torch
import measure
import night
from family_report import publish
from frontier_data import FOLDER,shape
from long_achieved_study import PairedDistanceSchedule
from observed_finish_ladders import OUT
from orientation37_transfer import PARENT
from policy_impl import Navigator
from pooled_groups import WIDTH,fit_pooled
from protocol import HERE,SEED,Schedule,course,digest,read
from retry_candidates import rides

BANDS=(8,12,16,24,32)
ARMS=("uniform","frontier")
BUDGETS=(16384,65536,131072,262144)
WARM="orientation37-nested-B"


def prepare():
    d=read(OUT/"result.json")
    assert d["eligible"]
    schedule={}
    scores={}
    geometry={}
    for split in ("train","held"):
        results=read(OUT/split/"result.json")
        bank={str(b):[] for b in BANDS}
        pairs={}
        geometry[split]=set()
        for t,sha in sorted(results["files"].items()):
            f=OUT/split/"cases"/(t+".json")
            assert digest(f)==sha
            levels=read(f)["levels"]
            if len(levels)<len(BANDS): continue
            selected=levels[:len(BANDS)]
            assert tuple(v["band"] for v in selected)==BANDS
            g=selected[0]["row"]["geometry"]
            assert g not in geometry[split]
            geometry[split].add(g)
            for v in selected:
                row=v["row"]
                assert shape(row["grid"])==g and v["witness"]["success"]
                bank[str(v["band"])].append(row)
            pairs[t]=dict(tasks=[v["row"]["task_id"] for v in selected],baseline=[v["greedy"]["success"] for v in selected])
        hashes={v["task_id"] for group in bank.values() for v in group}
        assert len(hashes)==len(pairs)*len(BANDS) and all(len(group)==len(pairs) for group in bank.values())
        scores[split]={str(b):dict(wins=sum(p["baseline"][i] for p in pairs.values()),n=len(pairs)) for i,b in enumerate(BANDS)}
        course.register(OUT/(split+".json"),bank)
        schedule[split]=pairs
    forbidden={shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev")}
    assert geometry["train"].isdisjoint(geometry["held"]|forbidden) and geometry["held"].isdisjoint(forbidden)
    assert len(schedule["train"])==120 and len(schedule["held"])==20
    course.register(OUT/"matched-parents.json",dict(train=schedule["train"],held=schedule["held"],baseline=scores,
                    source=digest(OUT/"result.json"),train_bank=digest(OUT/"train.json"),held_bank=digest(OUT/"held.json")))


def register():
    spec=dict(code=digest(Path(__file__)),parents=digest(OUT/"matched-parents.json"),train=digest(OUT/"train.json"),
              held=digest(OUT/"held.json"),baseline=digest(PARENT/"dev-native-cpu-replay.json"),source=digest(PARENT/"weights.pt"),
              native=digest(FOLDER/"train.json"),seed=SEED,device="cuda",group=4,starts=16,lr=.000025,epochs=2,temperature=.25,
              budgets=BUDGETS,design="Use only parents with all five nested start bands 6–8/10–12/14–16/20–24/26–32 "
              "from a single observed route ending on original B: 120 training parents, 20 absolutely disjoint held. "
              "Each ten original GRPO groups contain six nested starts, one hard native A, one ordinary native start, "
              "one previous skill and one failed task retry (or a native start). Both warm arms start at the same cap "
              "chosen from the initial held20: open the next tier only after >=65% success and >=60% on earlier tiers. "
              "Re-assess after each block, move at most one tier, retreat if the current tier falls below 35%. Uniform "
              "samples all open levels equally. Frontier keeps a level per parent, initially its first known greedy failure "
              "within the held cap, raising one on >=3/4 successes and dropping one on 0/4, otherwise repeating. "
              "Fixed family/parent decks and same background policy in both arms. Never use witness commands for gradient "
              "updates or at evaluation. Re-drive all held20 at every tier and original held40 independently; native dev "
              "is unchanged. After the four warm budgets run the better course cold through 131072 (starts at lowest "
              "tier, no warm parent scores). Repeat warm pair on seed+1 through the best point when dev exceeds 37.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def next_cap(cap,profile):
    rates=[profile[str(b)]["wins"]/profile[str(b)]["n"] for b in BANDS]
    if rates[cap]<.35: return max(0,cap-1)
    if rates[cap]>=.65 and all(r>=.60 for r in rates[:cap]): return min(len(BANDS)-1,cap+1)
    return cap


def initial_cap(scores):
    cap=0
    while cap<len(BANDS)-1 and next_cap(cap,scores)==cap+1: cap+=1
    return cap


class LadderSchedule(PairedDistanceSchedule):
    def __init__(self,pools,seed):
        Schedule.__init__(self,pools,seed)
        self.pairs=read(OUT/"matched-parents.json")["train"]
        self.draw_rng=random.Random(f"E103-observed-finish/parent/{seed}")
        self.level_rng=random.Random(f"E103-observed-finish/level/{seed}")
        self.families={k:{} for k in ("paired","hard","native")}
        for r in pools["native"]:
            t=r["task_id"]
            self.families["native"].setdefault(r["family"],[]).append(t)
            if t in self.pairs:
                for k in ("paired","hard"): self.families[k].setdefault(r["family"],[]).append(t)
        self.fdeck={}
        self.mdeck={}
        self.levels={}
        self.active=None
        self.transitions=Counter()

    def begin_block(self,cfg):
        self.cap=cfg["ladder_cap"]
        self.arm=cfg["ladder_arm"]
        if not self.levels:
            for t,p in self.pairs.items():
                first=next((i for i,won in enumerate(p["baseline"]) if not won),len(BANDS)-1)
                self.levels[t]=min(self.cap,first) if cfg["origin"]==WARM else 0
        self.levels={t:min(i,self.cap) for t,i in self.levels.items()}

    def next(self):
        slot=self.i%10
        self.active=None
        if slot>=7: return super().next()
        self.i+=1
        if slot==6: return self.deal("hard"),"hard-native"
        t=self.deal("paired")
        draw=self.level_rng.randrange(self.cap+1)
        level=self.levels[t] if self.arm=="frontier" else draw
        self.active=(t,level)
        return self.pairs[t]["tasks"][level],"ladder-"+str(BANDS[level])

    def observe_group(self,kind,wins,n):
        if self.active is None or self.arm!="frontier": return
        assert n==4 and kind.startswith("ladder-")
        t,k=self.active
        j=min(self.cap,k+1) if wins>=3 else max(0,k-1) if wins==0 else k
        self.levels[t]=j
        self.transitions[(k,j)]+=1


def bank():
    pools=read(HERE/"train-pools.json")
    pools.update(read(FOLDER/"train.json"))
    pools.update({"ladder-"+k:v for k,v in read(OUT/"train.json").items()})
    return pools


def check():
    prepare()
    reg=register()
    pools=bank()
    matched=read(OUT/"matched-parents.json")
    index={v:(t,i) for t,p in matched["train"].items() for i,v in enumerate(p["tasks"])}
    train={r["task_id"] for rs in pools.values() for r in rs}
    held={v for p in matched["held"].values() for v in p["tasks"]}
    assert train.isdisjoint(held) and index.keys()<=train
    stages=[LadderSchedule(pools,SEED) for a in ARMS]
    for s,a in zip(stages,ARMS,strict=True): s.begin_block(dict(ladder_cap=3,ladder_arm=a,origin=WARM))
    sampled=[Counter(),Counter()]
    restored=None
    for i in range(1500):
        if i==700: restored=pickle.loads(pickle.dumps(stages))
        pairs=[s.next() for s in stages]
        if restored: assert [s.next() for s in restored]==pairs
        if i%10<6: assert len({index[t][0] for t,k in pairs})==1
        elif i%10<9: assert pairs[0]==pairs[1]
        for j,(s,(t,k)) in enumerate(zip(stages,pairs,strict=True)):
            assert t in train and t not in held
            sampled[j][k]+=1
            wins=i%5
            s.observe_group(k,wins,4)
            if wins<4: s.weak.add(t)
            if restored:
                restored[j].observe_group(k,wins,4)
                if wins<4: restored[j].weak.add(t)
    assert stages[1].transitions and all(sum(v[f"ladder-{b}"] for b in BANDS)==900 for v in sampled)
    stages[1].begin_block(dict(ladder_cap=1,ladder_arm="frontier",origin=WARM))
    assert max(stages[1].levels.values())<=1
    course.register(OUT/"schedule-check.json",dict(driver=reg["code"],draws=1500,matched_parents=900,restored=800,
                    changes={f"{i}/{j}":v for (i,j),v in stages[1].transitions.items()},counts=sampled))
    print("Matched five-tier native-goal course",len(matched["train"]),len(matched["held"]),matched["baseline"],flush=True)


def probe(folder):
    f=folder/"observed-ladder-probe.json"
    if f.exists():
        d=read(f)
        assert d["weights"]==digest(folder/"weights.pt") and d["bank"]==digest(OUT/"held.json")
        return d["scores"]
    net=Navigator().eval()
    net.load_state_dict(torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)["state"])
    pools=read(OUT/"held.json")
    pools["native40"]=read(FOLDER/"probe.json")["native"]
    scores={}
    for k,rs in pools.items():
        episodes=rides(net,rs,0.,SEED)
        assert [r["name"] for r in rs]==[v["name"] for v in episodes]
        course.register(folder/("observed-ladder-"+k+".json"),episodes)
        scores[k]=dict(n=len(rs),wins=sum(v["success"] for v in episodes))
    course.register(f,dict(bank=digest(OUT/"held.json"),weights=digest(folder/"weights.pt"),scores=scores))
    return scores


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    reg=register()
    assert read(OUT/"schedule-check.json")["driver"]==reg["code"] and (OUT/"report-check.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    pools=bank()
    rows={r["task_id"]:r for group in pools.values() for r in group}
    initialize_before=measure.initialize
    def initialize(origin,seed):
        learner=initialize_before("scratch" if origin=="scratch" else "grpo",seed)
        assert not learner.optim.state
        if origin!= "scratch":
            assert origin==WARM
            learner.net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
        for g in learner.optim.param_groups: g["lr"]=reg["lr"]
        return learner
    cap0=initial_cap(read(OUT/"matched-parents.json")["baseline"]["held"])
    caps={}
    points=[]
    def point(a,origin,seed,b):
        key=a,origin,seed
        cap=caps.get(key,cap0 if origin==WARM else 0)
        cfg=dict(method="grpo",origin=origin,course="observed-ladder-"+a,seed=seed,group=4,budget=b,starts_per_batch=WIDTH,
                 learning_rate=reg["lr"],ladder_arm=a,ladder_cap=cap,family_bank=reg["native"],observed_ladder_bank=reg["train"],
                 source_weights=reg["source"] if origin==WARM else "scratch")
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
            p=night.run(cfg,pools,rows,LadderSchedule)
        if origin==WARM: assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
        if p["dev"]>=50:
            night.verify_candidate(cfg,p)
            publish()
            return
        folder=HERE/"runs"/night.key(cfg)/str(b)
        scores=probe(folder)
        caps[key]=next_cap(cap,scores)
        points.append(dict(arm=a,origin=origin,seed=seed,budget=b,cap=BANDS[cap],next_cap=BANDS[caps[key]],scores=scores,
                           dev=p["dev"],stage=p["stage"],commands=p["commands"],weights=p["weights"],updates=p["updates"]))
        publish()
    stopped=lambda:(HERE/"verified-target.json").exists()
    for b in BUDGETS:
        for a in ARMS:
            point(a,WARM,SEED,b)
            if stopped(): return
    rank=lambda p:(p["dev"],p["stage"],-p["budget"])
    winner=max((p for p in points if p["budget"]==BUDGETS[-1]),key=rank)["arm"]
    peak=max(points,key=rank)
    for b in BUDGETS[:-1]:
        point(winner,"scratch",SEED,b)
        if stopped(): return
    if peak["dev"]>37:
        for b in BUDGETS:
            for a in ARMS:
                point(a,WARM,SEED+1,b)
                if stopped(): return
            if b==peak["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=points))


if __name__=="__main__":
    import sys
    from observed_ladder_course import check,main
    if sys.argv[1:]==["--check"]: check()
    else: main()
