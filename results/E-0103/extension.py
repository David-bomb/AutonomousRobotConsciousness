"""Перенос выбранного метода и контроль изменения только подачи сервисных задач."""
from collections import defaultdict, deque

from protocol import HERE, SEED, SHORT, LONG, Schedule, course, digest, read, save
from night import key, run, verify_candidate
from family_report import publish
from reserve_objectives import METHODS as RESERVE_METHODS


class ServiceSchedule(Schedule):
    levels = ("inline","turn1","turn2","turn3","two")
    slots = ("4","5")

    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        self.level=0
        self.recent=deque(maxlen=8)
        self.presented=0

    def next(self):
        slot=self.cycle[self.i % len(self.cycle)]
        if slot not in self.slots:
            return super().next()
        self.i+=1
        self.presented+=1
        label=self.levels[self.level]
        # Retain rehearsal at either end of the ladder. A fixed slot also keeps optional stations in training.
        if self.presented%5==0:
            label=slot
        elif self.presented%4==0 and self.level>0:
            label=self.levels[self.level-1]
        if not self.draws.get(label):
            self.draws[label]=self.rng[label].sample(self.keys[label],len(self.keys[label]))
        return self.draws[label].pop(),label

    def observe_group(self,label,wins,n):
        if label!=self.levels[self.level]:
            return
        self.recent.append(wins/n)
        if len(self.recent)==8:
            fraction=sum(self.recent)/8
            advance = fraction >= .7 and self.level<len(self.levels)-1
            retreat = fraction <= .2 and self.level>0
            if advance or retreat:
                self.level+=1 if advance else -1
                self.recent.clear()


class ObstacleSchedule(ServiceSchedule):
    levels = ("detour4","detour8","detour16","detour24")
    slots = ("6","short")


COURSES = {"service-bridge":ServiceSchedule, "obstacle-bridge":ObstacleSchedule}


def configure_pools(bridge=None):
    pools=read(HERE/"train-pools.json")
    if bridge:
        if bridge not in COURSES:
            raise ValueError(f"Unknown curriculum {bridge}")
        folder=HERE/bridge
        check=read(folder/"check.json")
        assert check.get("train",check.get("sha256"))==digest(folder/"train.json") and check["source"]==digest(HERE/"train-pools.json")
        pools.update(read(folder/"train.json"))
    rows={r["task_id"]:r for pool in pools.values() for r in pool}
    assert all("train" in r["name"] and r["feasible_length"] is not None for r in rows.values())
    return pools,rows


def compare(cfg,bridge=None):
    pools,rows=configure_pools(bridge)
    if bridge:
        cfg=dict(cfg,course=bridge,bridge_hash=digest(HERE/bridge/"train.json"))
    value=run(cfg,pools,rows,COURSES[bridge] if bridge else Schedule)
    if value["dev"]>=50 and not (HERE/"verified-target.json").exists():
        verify_candidate(cfg,value)
    publish()
    return value


def reserve_comparisons():
    if (HERE/"verified-target.json").exists():
        return
    check=read(HERE/"reserve-check.json")
    assert check["implementation"]==digest(HERE/"reserve_objectives.py")
    queue=[dict(origin=o,method=m,group=g,seed=SEED,budget=SHORT,status="planned",
                reserve_source=check["implementation"]) for g in (16,32) for m in RESERVE_METHODS
           for o in ("scratch","grpo","sarsa")]
    course.register(HERE/"reserve-queue.json",queue)
    receipts=[]
    for cfg in queue:
        receipts.append(compare(cfg))
        if receipts[-1]["dev"]>=50:
            return
    leader=min(receipts,key=lambda r:(-r["dev"],-r["stage"],r["bumps"]))
    cfg=leader["config"]
    for seed in (SEED,SEED+1):
        trial=dict(cfg,seed=seed,budget=LONG)
        control={k:v for k,v in trial.items() if k!="reserve_source"}
        a=compare(dict(control,method="grpo"))
        if a["dev"]>=50:
            return
        b=compare(trial)
        if b["dev"]>=50:
            return
        if b["dev"]<=a["dev"]:
            break


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"primary-complete.json").exists()
    nominated=read(HERE.parent/"E-0101/official/ppo/nomination.json")["nominee"]
    course.register(HERE/"additional-donors.json",dict(ppo=dict(weights="E-0101/"+nominated["weights"],
                    sha256=nominated["sha256"],pretraining="E-0101 PPO families")))
    scores=defaultdict(list)
    for cfg in read(HERE/"confirmation-queue.json"):
        if cfg["method"]!="grpo":
            s=read(HERE/"runs"/key(cfg)/str(LONG)/"summary.json")
            scores[(cfg["method"],cfg["group"],cfg["origin"])].append(s)
    assert all(len(v)==2 for v in scores.values())
    def ordering(item):
        _,v=item
        return (-sum(s["dev"] for s in v),-sum(s["stage"] for s in v),sum(s["bumps"] for s in v))
    (chosen,group,origin),_=min(scores.items(),key=ordering)
    queue=[dict(origin="ppo",method=m,group=group,seed=SEED,budget=LONG,status="planned") for m in (chosen,"grpo")]
    course.register(HERE/"transfer-queue.json",dict(selected_origin=origin,ranking="two long seeds by dev, stage, bumps",runs=queue))
    for cfg in queue:
        if compare(cfg)["dev"]>=50:
            return
    # From the checkpoint before the observed service regression; existing common-course receipts are reused.
    control=dict(origin="grpo",method="grpo",group=16,seed=SEED,budget=SHORT,status="planned")
    for bridge,indices in (("service-bridge",(3,4)),("obstacle-bridge",(2,5))):
        if (HERE/"verified-target.json").exists():
            return
        for seed in (SEED,SEED+1):
            for budget in ((SHORT,LONG) if seed==SEED else (LONG,)):
                cfg=dict(control,seed=seed,budget=budget)
                a=compare(cfg)
                if a["dev"]>=50:
                    return
                b=compare(cfg,bridge)
                if b["dev"]>=50:
                    return
            if seed==SEED and b["dev"]<=a["dev"] and sum(b["skills"][i]-a["skills"][i] for i in indices)<=0:
                break
    for change in (dict(course="eight-starts",starts_per_batch=8),dict(course="temperature-050",temperature=.5)):
        if (HERE/"verified-target.json").exists():
            return
        for seed in (SEED,SEED+1):
            for budget in ((SHORT,LONG) if seed==SEED else (LONG,)):
                cfg=dict(control,seed=seed,budget=budget)
                a=compare(cfg)
                if a["dev"]>=50:
                    return
                b=compare(dict(cfg,**change))
                if b["dev"]>=50:
                    return
            if seed==SEED and b["dev"]<=a["dev"]:
                break
    if not (HERE/"verified-target.json").exists():
        reserve_comparisons()
    if not (HERE/"verified-target.json").exists():
        save(HERE/"extension-complete.json",dict(chosen=chosen,group=group))


if __name__=="__main__":
    # Keep the qualified sampler class name stable in checkpoints across CLI and imports.
    from extension import main as run_extension
    run_extension()
