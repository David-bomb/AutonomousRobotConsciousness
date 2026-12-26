"""Подавать в GRPO целые карты, на которых одно изменённое решение приводило к успеху."""
from collections import Counter
import pickle
from pathlib import Path
import random
import sys
import torch
import numpy as np
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
import measure
import night
from family_report import publish
from pooled_groups import WIDTH,fit_pooled
from service_head_bank import OUT as BANK
from service_wall45_transfer import SOURCES,ARMS as COLS
from service_leaf_training import TARGET
import service_window_training as base
import diagonal_restricted as diag
from frontier_data import FOLDER
from retry_course import RetrySchedule

OUT=HERE/"rescue44-course"
ARMS=("wall","service","diagonal")
WAYS=("uniform","repairable")
BUDGETS=(4096,16384)

def selection():
    b=read(BANK/"result.json")
    assert b["data"]==digest(BANK/"data.npz")
    with np.load(BANK/"data.npz",allow_pickle=False) as z:
        ids=set(z["index"][z["rescue"]].tolist())
        wins=set(z["index"][z["won"]>0].tolist())
    assert len(ids)==198 and len(wins)==355 and not ids&wins
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in r["name"] for r in rows)
    return dict(repairable=[r["task_id"] for i,r in enumerate(rows) if i in ids],uniform=[r["task_id"] for r in rows])

def register():
    sel=selection()
    course.register(OUT/"tasks.json",sel)
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights={k:digest(f/"weights.pt") for k,f in SOURCES.items()},
        arms=ARMS,ways=WAYS,source=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),tasks=digest(OUT/"tasks.json"),
        code={f:digest(HERE/f) for f in ("service_head_bank.py","service_wall45_transfer.py","diagonal_restricted.py",
             "service_window_training.py","retry_course.py","night.py","objectives.py","pooled_groups.py")},
        T=.25,G=4,starts=WIDTH,online=BUDGETS,online_lr=.000025,epochs=2,
        design="In each ten starts, draw first four from 960 native train or 198 training maps solved by a single change of a greedy 44 action in actual train episodes. Uniform by family, shuffled decks. Remaining six slots use background sampling, one earlier skill and one weak retry if available. Same 44 or 45 source, restrict GRPO to wall, service or diagonal parameters. Train always from original start, without supplying any previously successful actions. Repeat the best pair on seed+1 through peak budget if best dev>45 or targeted beats corresponding uniform and reaches >=44. Stop on independently verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def pools():
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    assert all("train" in row["name"] for row in rows.values())
    return bank,rows

class RescueSchedule(RetrySchedule):
    def __init__(self,bank,seed):
        super().__init__(bank,seed)
        self.family.update({r["task_id"]:r["family"] for r in bank["native"]})
        self.rng_focus=random.Random(f"E103-rescue/{seed}")
        self.queue=[]
        self.entries={}

    def begin_block(self,cfg):
        assert cfg["course"] in WAYS and cfg["tasks"]==digest(OUT/"tasks.json")
        if self.decision:
            assert self.decision==cfg["course"]
            return
        self.decision=cfg["course"]
        self.variant="retry-uniform"
        self.focus=self.by_family(read(OUT/"tasks.json")[cfg["course"]])

    def next(self):
        if self.i%10>=4:return super().next()
        self.i+=1
        if not self.queue:self.queue=self.rng_focus.sample(sorted(self.focus),len(self.focus))
        f=self.queue.pop()
        if not self.entries.get(f):
            self.entries[f]=self.rng_focus.sample(self.focus[f],len(self.focus[f]))
        return self.entries[f].pop(),"native-"+self.decision

def check():
    torch.set_num_threads(1)
    bank,rows=pools()
    sel=selection()
    course.register(OUT/"tasks.json",sel)
    proof={}
    allpicks=[]
    for way in WAYS:
        plan=RescueSchedule(bank,SEED)
        cfg=dict(course=way,tasks=digest(OUT/"tasks.json"))
        plan.begin_block(cfg)
        every=set()
        records=[]
        assert len(plan.focus)==10
        for i in range(1200):
            key,kind=plan.next()
            if i%10<4:
                assert key in sel[way] and kind=="native-"+way
                every.add(key)
            if i%10==8:assert kind in ("1","2","3","4","5")
            if i%10==9:assert kind=="retry"
            plan.weak.add(key)
            records.append([key,kind])
        proof[way]=dict(unique=len(every),families=Counter(rows[q]["family"] for q in sel[way]))
        allpicks.append(records)
        clone=pickle.loads(pickle.dumps(plan))
        clone.begin_block(cfg)
        for _ in range(128):assert clone.next()==plan.next()
    assert all(a==b for i,(a,b) in enumerate(zip(*allpicks)) if 4<=i%10<=8)
    for k,f in SOURCES.items():assert read(f/"dev-native-cpu-replay.json")["weights"]==digest(f/"weights.pt")
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),proof=proof,
        checks=[digest(HERE/v/"check.json") for v in ("wall45-transfer","diagonal-restricted","pooled-groups")]))
    print(read(OUT/"check.json"),flush=True)

def point(key,arm,way,b,seed,bank,rows):
    donor=SOURCES[key]
    tag=f"rescue44-{key}-{arm}"
    old=measure.initialize
    def initialize(name,selected):
        assert name==tag and seed==selected
        learner=old("grpo",seed)
        learner.net.load_state_dict(torch.load(donor/"weights.pt",map_location="cuda",weights_only=True)["state"])
        assert not learner.optim.state
        for g in learner.optim.param_groups:
            assert g["weight_decay"]==0
            g["lr"]=.000025
        if arm=="diagonal":diag.restrict(learner.net)
        else:base.limit(learner.net)
        return learner
    cfg=dict(method="grpo",group=4,origin=tag,course=way,seed=seed,budget=b,starts_per_batch=WIDTH,learning_rate=.000025,
             family_bank=digest(FOLDER/"train.json"),tasks=digest(OUT/"tasks.json"),source_weights=digest(donor/"weights.pt"))
    with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled),patch.object(base,"COLUMNS",COLS.get(arm,[])):
        s=night.run(cfg,bank,rows,RescueSchedule)
        assert s["config"]==cfg
        assert read(HERE/"baselines"/f"{tag}-{seed}"/"dev/rides.json")==read(donor/"dev/rides.json")
        path=HERE/"runs"/night.key(cfg)/str(b)
        a,c=base.state(donor),base.state(path)
        if arm=="diagonal":
            changes=diag.unchanged(a,c) if any(not torch.equal(v,c[k]) for k,v in a.items()) else 0
        else:changes=base.diff(a,c)
    if s["dev"]>=50:night.verify_candidate(cfg,s)
    publish()
    out=dict(parent=key,arm=arm,way=way,budget=b,seed=seed,changed=changes,**{k:s[k] for k in ("dev","stage","commands","updates","weights")})
    course.register(OUT/"points"/f"{tag}-{way}-{seed}-{b}.json",out)
    return out

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"wall45-transfer/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    bank,rows=pools()
    results=[]
    repeat=[]
    for b in BUDGETS:
        for key in SOURCES:
            for arm in ARMS:
                for way in WAYS:
                    results.append(point(key,arm,way,b,SEED,bank,rows))
                    if TARGET.exists():return
    pairs=[]
    for a,c in zip(results[::2],results[1::2],strict=True):
        assert [a["way"],c["way"]]==list(WAYS)
        if max(a["dev"],c["dev"])>45 or c["dev"]>=44 and c["dev"]>a["dev"]:pairs.append((a,c))
    if pairs:
        a,c=max(pairs,key=lambda p:(max(k["dev"] for k in p),p[1]["dev"]-p[0]["dev"],-p[0]["budget"]))
        for b in BUDGETS:
            for way in WAYS:
                repeat.append(point(a["parent"],a["arm"],way,b,SEED+1,bank,rows))
                if TARGET.exists():return
            if b==a["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
