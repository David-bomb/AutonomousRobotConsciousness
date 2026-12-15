"""Сравнить исходную карту, перемешанные ширины и последовательное раскрытие боковых проходов."""
from collections import Counter
from pathlib import Path
import pickle
import random
from unittest.mock import patch

import torch
import measure
import night
from family_report import publish, side_passage_tasks
from frontier_data import FOLDER
from long_achieved_study import PairedDistanceSchedule
from observed_side_passages import LEVELS, OUT
from orientation37_transfer import PARENT
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, Schedule, course, digest, read
from retry_candidates import rides
from train_policy_drift import network

WARM="orientation37-side-passages"
BUDGETS=(4096,16384,65536,131072)
ARMS=("native","shuffled","ordered")


def prepare():
    study=read(OUT/"result.json")
    assert study["eligible"]
    matched={}
    profile={}
    for split,s in study["scores"].items():
        pairs={}
        extras={}
        seen={}
        sums=Counter()
        for tid,sha in s["cases"].items():
            path=OUT/split/(tid+".json")
            assert digest(path)==sha
            case=read(path)
            levels=case["levels"]
            if case["collision"] or len({v["floors"] for v in levels.values()})<3:
                continue
            if len({v["row"]["feasible_length"] for v in levels.values()})!=1:
                continue
            # Identical grids share one task ID and canonical name; prefer the native name.
            rows={v["row"]["task_id"]:v["row"] for k in LEVELS for v in [levels[k]]}
            assert rows[tid]["name"]==levels["native"]["row"]["name"]
            assert len({v["witness"]["actual_return"] for v in levels.values()})==1
            for key,row in rows.items():
                assert key not in seen
                seen[key]=tid
                if key!=tid:
                    extras[key]=row
            pairs[tid]=[levels[k]["row"]["task_id"] for k in LEVELS]
            for k in LEVELS:
                sums[k]+=levels[k]["greedy"]["success"]
        matched[split]=pairs
        profile[split]=dict(n=len(pairs),wins=sums)
        course.register(OUT/(split+"-bank.json"),dict(variants=list(extras.values())))
    assert len(matched["train"])==105 and len(matched["held"])==7
    course.register(OUT/"width-pairs.json",dict(pairs=matched,profile=profile,source=digest(OUT/"result.json")))


def registration():
    spec=dict(driver=digest(Path(__file__)),data=digest(OUT/"width-pairs.json"),train=digest(OUT/"train-bank.json"),
              held=digest(OUT/"held-bank.json"),native=digest(FOLDER/"train.json"),source=digest(PARENT/"weights.pt"),
              seed=SEED,device="cuda",group=4,starts=WIDTH,lr=.000025,temperature=.25,epochs=2,budgets=BUDGETS,
              design="Keep only parents with at least three different widths and identical feasible length and witness "
              "return at all four widths. Original A, original B, all services and normal stocks. Same family/parent decks "
              "for 105 train; seven distinct held parents control a common cap for both varied orders. Per ten groups, "
              "six draw a chosen parent, two draw a normal native, one an earlier skill and one repeats a failure or draws "
              "a native. Native control always uses original width on the chosen parents. Shuffled and ordered each use "
              "every open width exactly once per complete per-parent cycle; ordered goes narrow to wide, shuffled uses "
              "a deterministic permutation independent of training RNG. Reset cycles only when the common cap changes. "
              "After each budget the ordered arm sets the next cap for BOTH variants, advance one if >=5/7 current "
              "and >=4/7 all easier, fall one if <=2/7 current. Record actual exposures at equal command budgets. Test "
              "all warm on 4096/16384/65536/131072. Run native control and best varied order cold through 65536; the "
              "best varied arm then sets their shared cap. Repeat highest warm varied point and native control on seed+1 "
              "through that budget if above source37 and matching native control. Always profile held40, stage100, dev100. "
              "No route, family or width inputs to the actor. Stop at authenticated original greedy dev50.")
    course.register(OUT/"course-registration.json",spec)
    return spec


class WidthSchedule(PairedDistanceSchedule):
    def __init__(self,pools,seed):
        Schedule.__init__(self,pools,seed)
        self.seed=seed
        self.pairs=read(OUT/"width-pairs.json")["pairs"]["train"]
        self.draw_rng=random.Random(f"E103/native-width/{seed}")
        self.families={"paired":{},"native":{}}
        for r in pools["native"]:
            for k in ("native","paired") if r["task_id"] in self.pairs else ("native",):
                self.families[k].setdefault(r["family"],[]).append(r["task_id"])
        self.fdeck={}
        self.mdeck={}
        self.cap=None
        self.count=Counter()

    def begin_block(self,cfg):
        self.arm=cfg["width_order"]
        if self.cap!=cfg["width_cap"]:
            self.count.clear()
        self.cap=cfg["width_cap"]
        assert self.arm in ARMS and 0<=self.cap<4

    def next(self):
        if self.i%10>=6:
            return super().next()
        self.i+=1
        tid=self.deal("paired")
        cycle,offset=divmod(self.count[tid],self.cap+1)
        self.count[tid]+=1
        level=offset
        if self.arm=="native":
            level=3
        elif self.arm=="shuffled":
            deck=list(range(self.cap+1))
            random.Random(f"{self.seed}/{tid}/{self.cap}/{cycle}").shuffle(deck)
            level=deck[offset]
        return self.pairs[tid][level],"width-"+LEVELS[level]


def cap_after(cap,wins):
    if wins[LEVELS[cap]]<=2:
        return max(0,cap-1)
    if wins[LEVELS[cap]]>=5 and all(wins[k]>=4 for k in LEVELS[:cap]):
        return min(3,cap+1)
    return cap


def bank():
    pools=read(HERE/"train-pools.json")
    pools.update(read(FOLDER/"train.json"))
    pools.update(side_passage_tasks(digest(OUT/"train-bank.json")))
    return pools


def check():
    prepare()
    reg=registration()
    pools=bank()
    mp=read(OUT/"width-pairs.json")["pairs"]
    index={t:p for p,seq in mp["train"].items() for t in seq}
    allowed={r["task_id"] for v in pools.values() for r in v}
    held={t for seq in mp["held"].values() for t in seq}
    assert index.keys()<=allowed and held.isdisjoint(allowed)
    ss=[WidthSchedule(pools,SEED) for a in ARMS]
    for s,a in zip(ss,ARMS,strict=True):
        s.begin_block(dict(width_order=a,width_cap=3))
    decks={a:{} for a in ARMS}
    restored=None
    for i in range(4000):
        if i==2000:
            restored=pickle.loads(pickle.dumps(ss))
        draws=[s.next() for s in ss]
        if restored:
            assert draws==[s.next() for s in restored]
        if i%10<6:
            assert len({index[t] for t,k in draws})==1
            for a,(t,k) in zip(ARMS,draws,strict=True):
                decks[a].setdefault(index[t],[]).append(k.removeprefix("width-"))
        elif i%10<9:
            assert len(set(draws))==1
        for j,(s,(t,k)) in enumerate(zip(ss,draws,strict=True)):
            assert t in allowed and t not in held
            if i%3==0:
                s.weak.add(t)
                if restored:
                    restored[j].weak.add(t)
    cycles=0
    for parent,seq in decks["ordered"].items():
        for i in range(0,len(seq)-3,4):
            assert seq[i:i+4]==list(LEVELS) and sorted(decks["shuffled"][parent][i:i+4])==sorted(LEVELS)
            assert decks["native"][parent][i:i+4]==["native"]*4
            cycles+=1
    assert cycles and cap_after(1,dict(tight=6,one=5))==2 and cap_after(1,dict(tight=6,one=2))==0
    course.register(OUT/"course-check.json",dict(code=reg["driver"],registered_train=len(mp["train"]),held=len(mp["held"]),
                    tested_groups=4000,matched_parents=2400,paired_cycles=cycles,restored_groups=2000))
    print("Width curriculum QA",cycles,"matched four-level cycles",flush=True)


def profile(folder):
    receipt=folder/"width-held.json"
    if not receipt.exists():
        held=read(FOLDER/"probe.json")["native"]
        extra=read(OUT/"held-bank.json")["variants"]
        rows={r["task_id"]:r for r in held+extra}
        pairs=read(OUT/"width-pairs.json")["pairs"]["held"]
        net=network(folder/"weights.pt")
        scored={}
        for i,k in enumerate((*LEVELS,"held40")):
            sample=held if k=="held40" else [rows[seq[i]] for seq in pairs.values()]
            rs=rides(net,sample,0.,SEED)
            assert [r["name"] for r in sample]==[r["name"] for r in rs]
            course.register(folder/("width-held-"+k+".json"),rs)
            scored[k]=dict(n=len(rs),wins=sum(r["success"] for r in rs))
        course.register(receipt,dict(weights=digest(folder/"weights.pt"),bank=digest(OUT/"held-bank.json"),scores=scored))
    d=read(receipt)
    assert d["weights"]==digest(folder/"weights.pt") and d["bank"]==digest(OUT/"held-bank.json")
    return d["scores"]


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"course-complete.json").exists():
        return
    reg=registration()
    assert read(OUT/"course-check.json")["code"]==reg["driver"] and (OUT/"report-check.json").exists()
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    pools=bank()
    rows={r["task_id"]:r for v in pools.values() for r in v}
    orig=measure.initialize
    def initialize(name,seed):
        assert name in ("scratch",WARM)
        learner=orig("grpo" if name==WARM else "scratch",seed)
        if name==WARM:
            learner.net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for group in learner.optim.param_groups:
            group["lr"]=reg["lr"]
        return learner
    history=[]
    def series(arms,origin,seed,budgets,reference):
        cap=0
        if origin==WARM:
            wins=read(OUT/"width-pairs.json")["profile"]["held"]["wins"]
            while cap<3 and cap_after(cap,wins)>cap:
                cap+=1
        for b in budgets:
            following=cap
            for arm in arms:
                cfg=dict(method="grpo",origin=origin,course="side-passages-"+arm,seed=seed,group=4,budget=b,starts_per_batch=WIDTH,
                         learning_rate=reg["lr"],width_order=arm,width_cap=cap,family_bank=reg["native"],side_passage_bank=reg["train"],
                         source_weights=reg["source"] if origin==WARM else "scratch")
                with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
                    p=night.run(cfg,pools,rows,WidthSchedule)
                if origin==WARM:
                    assert read(HERE/"baselines"/f"{origin}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
                if p["dev"]>=50:
                    night.verify_candidate(cfg,p)
                    publish()
                    return True
                scores=profile(HERE/"runs"/night.key(cfg)/str(b))
                if arm==reference:
                    following=cap_after(cap,{k:v["wins"] for k,v in scores.items()})
                history.append(dict(arm=arm,origin=origin,seed=seed,budget=b,cap=cap,held=scores,
                               **{k:p[k] for k in ("dev","stage","commands","updates","weights")}))
                publish()
            course.register(OUT/"caps"/f"{origin}-{seed}-{b}.json",dict(cap=cap,following=following,reference=reference))
            cap=following
        return False
    if series(ARMS,WARM,SEED,BUDGETS,"ordered"):
        return
    varied=[r for r in history if r["arm"]!="native"]
    peak=max(varied,key=lambda r:(r["dev"],r["stage"],-r["budget"]))
    winner=peak["arm"]
    control=next(r for r in history if r["arm"]=="native" and r["budget"]==peak["budget"])
    if series(("native",winner),"scratch",SEED,BUDGETS[:-1],winner):
        return
    if peak["dev"]>max(37,control["dev"]):
        budgets=[b for b in BUDGETS if b<=peak["budget"]]
        if series(("native",winner),WARM,SEED+1,budgets,winner):
            return
    course.register(OUT/"course-complete.json",dict(registration=digest(OUT/"course-registration.json"),points=history))


if __name__=="__main__":
    import sys
    from side_passage_course import check,main
    if sys.argv[1:]==["--check"]:
        check()
    else:
        main()
