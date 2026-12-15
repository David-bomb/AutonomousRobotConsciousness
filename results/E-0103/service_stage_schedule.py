"""Расписание отдельного урока E-0103. Состояние сохраняется в штатном state.pt."""
from collections import defaultdict
import random

from protocol import read
from retry_course import RetrySchedule
from service_stage_data import BRIDGE, OUT, SIZES


class Lessons(RetrySchedule):
    def __init__(self, pools, seed):
        super().__init__(pools, seed)
        self.course_rng = random.Random(f"lessons/{seed}")
        self.shuffle_rng = random.Random(f"lesson-order/{seed}")
        self.order = read(OUT/"data.json")["nested"]
        self.parents = {x["task_id"]:x["name"] for k in ("4","5") for x in pools[k]}
        self.group = {x["task_id"]:x["group"] for k in ("4","5") for x in pools[k]}
        self.bridge = {k:[(x["parent"],x["task_id"],x["required"]) for x in pools[k]] for k in BRIDGE}
        self.mode = None
        self.review = 0

    def begin_block(self, cfg):
        super().begin_block(cfg)
        mode = cfg["arm"], cfg["lesson"], cfg["size"]
        if mode == self.mode:
            return
        self.mode = mode
        self.weak.clear()
        self.pending = []
        self.deal_decks = {}
        self.slot = 0
        arm, skill, size = mode
        if skill == "mixed":
            return
        assert size in SIZES[skill]
        native = self.order[skill][:size]
        parents = {self.parents[x] for x in native}
        self.layers = BRIDGE[:4] if skill=="4" else ("two",)
        self.options = defaultdict(list)
        for k in self.layers:
            for parent,task,service in self.bridge[k]:
                if parent in parents:
                    self.options[k,service].append(task)
        self.groups = (0,1) if skill=="4" and arm=="required" else (0,1,2,3)
        for x in native:
            if self.group[x] in self.groups:
                self.options[skill,self.group[x]].append(x)
        self.allowed = {x for vs in self.options.values() for x in vs}

    def draw_one(self, k):
        if not self.deal_decks.get(k):
            source = self.options[k]
            assert source, k
            self.deal_decks[k] = self.course_rng.sample(source,len(source))
        return self.deal_decks[k].pop()

    def cycle(self):
        arm, skill, _ = self.mode
        cards = []
        for k in self.layers:
            services = ("FR","RF") if k=="two" else ("F","R")
            for s in services:
                cards.append((self.draw_one((k,s)),k))
        for i in range(12):
            g = self.groups[i%len(self.groups)]
            cards.append((self.draw_one((skill,g)),f"s{skill}-g{g}"))
        if arm=="shuffled":
            self.shuffle_rng.shuffle(cards)
        return cards

    def next(self):
        arm, skill, _ = self.mode
        if skill=="mixed":
            return super().next()
        slot = self.slot%10
        self.slot += 1
        if arm=="rehearsal" and slot in (2,5,8):
            k = str(1+self.review%3)
            self.review += 1
            return self.rng[k].choice(self.keys[k]),"review-"+k
        if slot in (3,6,9):
            self.weak.intersection_update(self.allowed)
            if self.weak:
                x = self.rng["retry"].choice(sorted(self.weak))
                self.weak.remove(x)
                return x,"retry"
        if not self.pending:
            self.pending = self.cycle()
        task, kind = self.pending.pop(0)
        self.weak.discard(task)
        return task,kind
