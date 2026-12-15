"""GRPO на равнодлинных учебных префиксах и суффиксах дорог при общей полной задаче."""
import random

from endpoint_data import OUT
from family_report import publish
from frontier import probes
from frontier_data import BANDS, FOLDER
from night import key, run, verify_candidate
from protocol import HERE, SEED, Schedule, course, digest, read
from retry_course import BUDGETS

VARIANTS=("endpoint-suffix","endpoint-prefix")


class EndpointSchedule(Schedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        manifest=read(OUT/"tasks.json")
        self.parents=[p for group in manifest["parents"].values() for p in group]
        self.pairs=[(p,i) for p in range(len(self.parents)) for i in range(5)]
        self.order=random.Random(f"E103-short-segments/{seed}")
        self.native_order=random.Random(f"E103-whole-roads/{seed}")
        self.deck=[]
        self.whole=[]

    def begin_block(self,cfg):
        self.side=cfg["course"].removeprefix("endpoint-")
        assert self.side in ("prefix","suffix")

    def next(self):
        turn=self.i
        self.i+=1
        slot=turn%10
        if slot<6:
            if not self.deck:
                self.deck=self.order.sample(self.pairs,len(self.pairs))
            p,i=self.deck.pop()
            return self.parents[p][self.side][i],BANDS[i]
        if slot==8:
            kind=str(1+(turn//10)%5)
            if not self.draws.get(kind):
                self.draws[kind]=self.rng[kind].sample(self.keys[kind],len(self.keys[kind]))
            return self.draws[kind].pop(),kind
        if not self.whole:
            self.whole=self.native_order.sample([p["native"] for p in self.parents],len(self.parents))
        task=self.whole.pop()
        if slot==9 and self.weak:
            task=self.rng["retry"].choice(sorted(self.weak))
            self.weak.remove(task)
            return task,"retry"
        return task,"native"


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"parent-course/complete.json").exists()
    probe=read(OUT/"probe-result.json")
    if not probe["gate"]:
        course.register(OUT/"complete.json",dict(reason="failed frozen training-bank calibration",probe=digest(OUT/"probe-result.json")))
        return
    reg=dict(seed=SEED,device="cuda",group=4,T=.25,lr=.0001,epochs=2,loss="GRPO",origin="E-0102 GRPO",
             protocol=digest(OUT/"probe-registration.json"),probe=digest(OUT/"probe-result.json"),tasks=digest(OUT/"tasks.json"),
             check=digest(OUT/"schedule-check.json"),train=digest(OUT/"train.json"),banks=digest(FOLDER/"train.json"),
             geo="Same parent, physical distance, service locations and stocks; goal moved along prefix or start moved along suffix.",
             variants=VARIANTS,budgets=BUDGETS,code={f:digest(HERE/f) for f in ("endpoint_course.py","night.py","objectives.py","measure.py")})
    assert read(OUT/"schedule-check.json")["driver"]==reg["code"]["endpoint_course.py"]
    course.register(OUT/"registration.json",reg)
    pools=read(HERE/"train-pools.json")
    pools.update(read(FOLDER/"train.json"))
    pools.update(read(OUT/"train.json"))
    rows={r["task_id"]:r for pool in pools.values() for r in pool}
    held=read(FOLDER/"probe.json")
    assert all("train" in r["name"] for r in rows.values())
    comparisons=[]
    def pair(seed,budget):
        scores={}
        for variant in VARIANTS:
            cfg=dict(method="grpo",group=4,seed=seed,origin="grpo",course=variant,budget=budget,
                     family_bank=reg["banks"],endpoint_bank=reg["train"],tasks=reg["tasks"])
            point=run(cfg,pools,rows,EndpointSchedule)
            if point["dev"]>=50:
                verify_candidate(cfg,point)
                publish()
                return
            folder=HERE/"runs"/key(cfg)/str(budget)
            probes(folder,folder/"weights.pt",held)
            publish()
            scores[variant]=point["dev"]
        comparisons.append(dict(seed=seed,budget=budget,**scores))
    for b in BUDGETS[:3]:
        pair(SEED,b)
        if (HERE/"verified-target.json").exists():
            return
    def gain(row):
        return row["endpoint-prefix"]>max(24,row["endpoint-suffix"])
    if any(map(gain,comparisons)):
        pair(SEED,BUDGETS[-1])
        if (HERE/"verified-target.json").exists():
            return
        best=max(filter(gain,comparisons),key=lambda r:(r["endpoint-prefix"],-r["budget"]))
        for b in BUDGETS:
            pair(SEED+1,b)
            if (HERE/"verified-target.json").exists():
                return
            if b==best["budget"]:
                break
    course.register(OUT/"complete.json",dict(comparisons=comparisons))


if __name__=="__main__":
    from endpoint_course import main as execute_main
    execute_main()
