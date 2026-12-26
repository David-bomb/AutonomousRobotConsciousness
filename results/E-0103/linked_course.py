"""Одинаковые учебные задачи в соседних группах на одной геометрии или на двух разных."""
import random

from frontier import probes
from frontier_data import FOLDER
from family_report import publish
from linked_inventory import OUT
from night import key, run, verify_candidate
from protocol import HERE, SEED, Schedule, course, digest, read
from retry_course import BUDGETS

VARIANTS=("linked-crossed","linked-continuous")


class LinkedSchedule(Schedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        manifest=read(OUT/"tasks.json")
        self.pairs=manifest["pairs"]
        assert manifest["width"]>=2 and manifest["width"]%2==0
        self.shuffle=random.Random(f"E103-linked-order/{seed}")
        self.core=[]
        self.packs=[]

    def begin_block(self,cfg):
        self.continuous=cfg["course"]=="linked-continuous"

    def core_task(self):
        if not self.core:
            if not self.packs:
                for families in self.pairs.values():
                    for candidates in families.values():
                        deck=self.shuffle.sample(candidates,len(candidates))
                        self.packs.extend(zip(deck[::2],deck[1::2]))
                self.shuffle.shuffle(self.packs)
            a,b=self.packs.pop()
            outer1,outer2=(a,b) if self.continuous else (b,a)
            self.core=[(outer2["outer"],"outer"),(b["inner"],"inner"),
                       (outer1["outer"],"outer"),(a["inner"],"inner")]
        return self.core.pop()

    def next(self):
        turn=self.i
        self.i+=1
        slot=turn%10
        if slot<8:
            return self.core_task()
        kind=str(1+(turn//10)%5)
        if slot==9 and self.weak:
            task=self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(task)
            return task,"retry"
        if not self.draws.get(kind):
            self.draws[kind]=self.rng[kind].sample(self.keys[kind],len(self.keys[kind]))
        return self.draws[kind].pop(),kind


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"leader-transfer/complete.json").exists()
    check=read(OUT/"schedule-check.json")
    assert check["driver"]==digest(HERE/"linked_course.py") and check["tasks"]==digest(OUT/"tasks.json")
    reg=dict(seed=SEED,origin="E-0102 GRPO",group=4,lr=.0001,T=.25,epochs=2,loss="GRPO",cuda=True,
             variants=VARIANTS,first=BUDGETS[:3],extension="after gain above 24 and paired control at same budget, extend pair to 524288, repeat best budget on seed+1",
             training=check["tasks"],change="within four groups, keep each inner/outer pair adjacent or cross the two outer tasks; identical task multiset, families, distances",
             reward="log-linear-exp native finish only",sources={f:digest(HERE/f) for f in ("linked_course.py","night.py","objectives.py","frontier.py")})
    course.register(OUT/"training-registration.json",reg)
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    probe_rows=read(FOLDER/"probe.json")
    assert all("train" in r["name"] for r in rows.values())
    results=[]
    def pair(seed,budget):
        scores={}
        for variant in VARIANTS:
            cfg=dict(method="grpo",group=4,origin="grpo",seed=seed,course=variant,budget=budget,
                     family_bank=digest(FOLDER/"train.json"),linked_pairs=reg["training"])
            point=run(cfg,bank,rows,LinkedSchedule)
            if point["dev"]>=50:
                verify_candidate(cfg,point)
                publish()
                return
            folder=HERE/"runs"/key(cfg)/str(budget)
            probes(folder,folder/"weights.pt",probe_rows)
            scores[variant]=point["dev"]
            publish()
        results.append(dict(seed=seed,budget=budget,**scores))
    for b in BUDGETS[:3]:
        pair(SEED,b)
        if (HERE/"verified-target.json").exists():
            return
    def better(r):
        return r["linked-continuous"]>max(24,r["linked-crossed"])
    if any(better(r) for r in results):
        pair(SEED,BUDGETS[-1])
        if (HERE/"verified-target.json").exists():
            return
        best=max((r for r in results if better(r)),key=lambda r:(r["linked-continuous"],-r["budget"]))
        for b in BUDGETS:
            pair(SEED+1,b)
            if (HERE/"verified-target.json").exists():
                return
            if b==best["budget"]:
                break
    course.register(OUT/"complete.json",dict(comparisons=results))


if __name__=="__main__":
    from linked_course import main as execute_main
    execute_main()
