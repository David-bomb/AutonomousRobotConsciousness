"""Парный онлайн-GRPO с передачей управления после собственного архивного префикса."""
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
import json
import random
from unittest.mock import patch

import torch

import measure
import night
from family_report import publish
from frontier import probes
from frontier_data import FOLDER
from native_success_inventory import OUT as ARCHIVE
from native_suffix_probe import OUT, PARENT
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, Schedule, course, digest, read

ORIGIN = "pooled25"
VARIANTS = ("native-no-prefix","native-reverse-prefix")
BUDGETS = (65536,131072,262144,524288)
selected = ContextVar("native_suffix_current_group")
original_collect = night.collect


class SuffixSchedule(Schedule):
    def __init__(self, pools, seed):
        super().__init__(pools, seed)
        solved = read(ARCHIVE/"success-inventory.json")["best"]
        self.strata = {}
        for row in pools["native"]:
            key = row["task_id"]
            status = "won" if key in solved else "unwon"
            self.strata.setdefault(status,{}).setdefault(row["family"],[]).append(key)
        self.order = random.Random(f"E103/native-suffix/{seed}")
        self.families = {}
        self.maps = {}
        self.level = {}
        self.retry_task = None
        self.last = None
        self.bands = tuple(read(OUT/"probe-result.json")["eligible"])+(0,)
        assert len(self.bands)>1

    def begin_block(self,cfg):
        self.reverse = cfg["course"]==VARIANTS[1]

    def draw(self,status):
        strata = self.strata[status]
        if not self.families.get(status):
            self.families[status] = self.order.sample(sorted(strata),len(strata))
        family = self.families[status].pop()
        key = (status,family)
        if not self.maps.get(key):
            options = sorted(strata[family])
            self.maps[key] = self.order.sample(options,len(options))
        return self.maps[key].pop()

    def next(self):
        slot = self.i%10
        self.i += 1
        self.last = None
        remaining = 0
        if slot<6:
            tid = self.draw("won")
            self.last = tid
            remaining = self.bands[self.level.get(tid,0)] if self.reverse else 0
            kind = f"reverse-{remaining}" if self.reverse else "full-control"
        elif slot==6:
            tid,kind = self.draw("won"),"native-review"
        elif slot in (7,8):
            tid,kind = self.draw("unwon"),"native-archive-failure"
            self.retry_task = tid
        else:
            tid,kind = self.retry_task,"repeat-native-archive-failure"
        selected.set((tid,remaining))
        return tid,kind

    def observe_group(self,kind,wins,count):
        if self.reverse and self.last is not None:
            level = self.level.get(self.last,0)
            self.level[self.last] = max(0,min(len(self.bands)-1,level+int(wins==count)-int(wins==0)))


@dataclass
class Trip:
    fresh: list
    prefix_len: int

    def __len__(self):
        return self.prefix_len + len(self.fresh)


def collect(learner,row,group,prefix):
    original_ride = course.CourseRide
    def prefilled(task):
        env = original_ride(task)
        for a in prefix:
            assert not env.step(int(a))[1]
        return env
    with patch.object(course,"CourseRide",prefilled):
        paths, records = original_collect(learner,row,group)
    trips = [Trip(p,len(prefix)) for p in paths]
    for path, r in zip(trips,records,strict=True):
        assert r["commands"]==prefix+"".join(str(step[1]) for step in path.fresh)
        assert len(path)==r["steps"] and path.fresh
    return trips,records


def fit(learner,trips,adv,method):
    return fit_pooled(learner,[p.fresh for p in trips],adv,method)


def register():
    pilot = read(OUT/"probe-result.json")
    assert pilot["eligible"]
    spec = dict(origin=ORIGIN, weights=digest(PARENT/"weights.pt"), archive=digest(ARCHIVE/"success-inventory.json"),
                pilot=digest(OUT/"probe-result.json"), source=digest(FOLDER/"train.json"), group=4, starts=WIDTH,
                lr=1e-4, temperature=.25, epochs=2, seed=SEED, device="cuda", budgets=BUDGETS, variants=VARIANTS,
                bands=pilot["eligible"]+[0], initialization="single verified 25/100 GRPO and fresh Adam for both",
                curriculum="Per ten groups select six previously solved native maps, one solved native review, two previously unsolved native maps, and repeat the last historic failure. Each stratum is family-balanced; identical parent stream at equal group indices. Prefix branch takes over with remaining successful route length chosen per map. Increase following 4/4 finishes and decrease following 0/4. The last level means original native start. Control always drives from original A. Different ride lengths yield different group counts at matched physical budgets.",
                objective="Same clipped GRPO of newly sampled suffix actions. Archive prefix never enters gradient. Costs and terminal reward count every prefix and every newly chosen command. No teacher action, route or clock in policy inputs. Full native initial conditions for all dev, stage and held40 drives.",
                repeat="If either exceeds 25, repeat both on seed+1 through the best budget. One independently reproduced native dev policy >=50 stops.",
                code={f:digest(HERE/f) for f in ("native_suffix_course.py","pooled_groups.py","night.py","objectives.py","native_suffix_probe.py")})
    course.register(OUT/"training-registration.json",spec)
    return spec


def costs(folder,point,best):
    counts = Counter()
    with (folder.parent/"groups.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            kind = row["kind"]
            remaining = int(kind.split("-")[-1]) if kind.startswith("reverse-") else 0
            prefix = best[row["task"]]["commands"][:-remaining] if remaining else ""
            for ride in row["rides"]:
                assert ride["commands"].startswith(prefix) and "train" in ride["name"]
                counts.update(physical=ride["steps"],replayed=len(prefix),sampled=ride["steps"]-len(prefix))
            counts.update(groups=1,mixed=int(0<row["wins"]<len(row["rides"])),varied=int(row["varying"]))
            if row["group"]==point["groups"]:
                break
    assert counts["physical"]==point["commands"]==counts["replayed"]+counts["sampled"]
    return counts


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"conservative-returns/complete.json").exists()
    spec = register()
    assert read(OUT/"training-check.json")["driver"]==spec["code"]["native_suffix_course.py"]
    best = read(ARCHIVE/"success-inventory.json")["best"]
    bank = read(FOLDER/"train.json")
    rows = {r["task_id"]:r for r in bank["native"]}
    held = read(FOLDER/"probe.json")
    learned = []
    init = measure.initialize
    def initialize(origin,seed):
        model = init("grpo",seed)
        assert origin==ORIGIN and not model.optim.state
        model.net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
        return model
    def drive(learner,row,group):
        tid,remaining = selected.get()
        assert row["task_id"]==tid and group==4
        prefix = best[tid]["commands"][:-remaining] if remaining else ""
        return collect(learner,row,group,prefix)
    def pair(seed,budget):
        for variant in VARIANTS:
            cfg = dict(method="grpo",group=4,origin=ORIGIN,seed=seed,course=variant,budget=budget,starts_per_batch=WIDTH,
                       family_bank=spec["source"],source_weights=spec["weights"],suffix_registration=digest(OUT/"training-registration.json"))
            with patch.object(night,"initialize",initialize),patch.object(measure,"initialize",initialize),patch.object(night,"collect",drive),patch.object(night,"fit",fit):
                point=night.run(cfg,bank,rows,SuffixSchedule)
            if point["dev"]>=50:
                night.verify_candidate(cfg,point)
                publish()
                return
            folder=HERE/"runs"/night.key(cfg)/str(budget)
            audit=costs(folder,point,best)
            course.register(folder/"prefix-costs.json",audit)
            probe=probes(folder,folder/"weights.pt",held)
            learned.append(dict(variant=variant,seed=seed,budget=budget,dev=point["dev"],stage=point["stage"],
                                native40=probe["native"]["wins"],weights=point["weights"],**audit))
            publish()
    for budget in BUDGETS:
        pair(SEED,budget)
        if (HERE/"verified-target.json").exists():
            return
    top=max(learned,key=lambda r:(r["dev"],r["stage"],-r["budget"]))
    if top["dev"]>25:
        for budget in BUDGETS:
            pair(SEED+1,budget)
            if (HERE/"verified-target.json").exists():
                return
            if budget==top["budget"]:
                break
    course.register(OUT/"complete.json",dict(outcomes=learned))


if __name__=="__main__":
    from native_suffix_course import main as execute
    execute()
