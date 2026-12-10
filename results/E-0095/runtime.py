"""Штатные поездки с терминальной наградой и независимыми загрузчиками."""
from collections import Counter

import numpy as np
import torch
from common import DEV, HERE, VALID, VALID_HASH, digest, lines, read
from episodes import Ride as OriginalRide, MOVES, Status, penalty
from policy_impl import encode, batch, Navigator

def qualify(ride, row):
    if ride["status"] != "SUCCESS":
        return False
    stage = row.get("stage")
    if stage == 1:
        return ride["steps"] <= row["shortest"] + 1
    if stage == 2 and "junction" in row:
        return ride["first_arm"] is True
    if stage in (4, 5):
        visits = ride["services"]  # порядок первых посещений
        required = row["required"]
        if row["group"] < 2:
            visits = "".join(symbol for symbol in visits if symbol in required)
        return visits == required
    return True


class Ride(OriginalRide):
    def __init__(self,row):
        super().__init__(row,"base")
        self.services = []
        self.first_arm = None

    def step(self,action):
        old = self.env.position
        self.env.step(MOVES[action])
        self.trace.append(48+action)
        self.bumps += int(not self.env.moved)
        self.observe_area()
        if self.env.moved:
            x,y = self.env.position
            symbol = self.env.level.grid[y][x]
            if symbol in "FR" and symbol not in self.services:
                self.services.append(symbol)
            if self.first_arm is None and old==tuple(self.row.get("junction",())):
                vx,vy = self.row["arm_delta"]
                dx,dy = x-old[0],y-old[1]
                if dx*vx+dy*vy:
                    self.first_arm = (dx,dy)==(vx,vy)
        done = self.env.status != Status.RUNNING
        success = self.env.status == Status.SUCCESS
        self.cost = penalty(self.env.steps,self.w+self.h,"base") if success else 0.
        reward = 1.-self.cost if success else 0.
        self.total += reward
        return reward,done

    def record(self):
        result = super().record()
        row = self.row
        result.update(services="".join(self.services),first_arm=self.first_arm,
                      stage=row.get("stage"),group=row.get("group"),geometry=row.get("geometry"),
                      reward="finish-v1")
        if "bypass_direction" in row:
            result["bypass_direction"] = row["bypass_direction"]
        result["qualified"] = qualify(result, row)
        return result

def bank(split):
    manifest=read(HERE/"data/manifest.json")["bank"]
    path=HERE/"data"/(split+".jsonl")
    if split not in ("train","stage") or digest(path)!=manifest[split]["sha256"]:
        raise ValueError(f"Unregistered split {split}")
    return lines(path)

def train_pool(rows):
    allowed = {r["name"]:r for r in bank("train")}
    if not rows or any(allowed.get(r["name"])!=r for r in rows):
        raise ValueError("Only released training rows may enter a rollout")
    return rows

def assess_rows(split):
    if split=="dev" and digest(DEV) == read(HERE/"data/manifest.json")["inputs"][str(DEV.relative_to(HERE.parents[1]))]:
        return lines(DEV)
    if split=="official" and digest(VALID)==VALID_HASH:
        return lines(VALID)
    raise ValueError(f"Unknown or changed evaluation bank {split}")

def summarize(records):
    if not records:
        return {"episodes":0}
    n = len(records)
    steps = sum(r["steps"] for r in records)
    stats=dict(episodes=n,commands=steps,maps=len({r["name"] for r in records}),
               geometries=len({r["geometry"] for r in records if r["geometry"]}),
               successes=sum(r["success"] for r in records),qualified=sum(r["qualified"] for r in records),
               collisions=sum(r["bumps"] for r in records),status=dict(Counter(r["status"] for r in records)),
               refuels=sum(r["refuels"] for r in records),repairs=sum(r["repairs"] for r in records),
               reached_cap=sum(r["penalty"]>=.15 for r in records))
    stats["bump_rate"] = stats["collisions"]/steps
    stats["nonzero_fraction"] = stats["successes"]/n
    for field in ("actual_return","penalty","coverage","steps","stale"):
        stats[field+"_quantiles"] = np.percentile([r[field] for r in records],[0,50,90,100]).tolist()
    wins=[r["penalty"] for r in records if r["success"]]
    stats["success_penalty_quantiles"] = np.percentile(wins,[0,50,90,100]).tolist() if wins else []
    return stats

def passed(stage,records):
    by = Counter(r["group"] for r in records if r["qualified"])
    wins = sum(by.values())
    if stage==1:
        return wins==16
    if stage==2:
        return wins>=14 and all(by[g]==1 for g in range(8,16))
    if stage==3:
        orientations={tuple(r["bypass_direction"]) for r in records if r["qualified"]}
        return wins>=16 and all(by[g]>=2 for g in range(6)) and len(orientations)==4
    if stage in (4,5):
        return wins>=17 and all(by[g]>=4 for g in range(4))
    return wins>=9

def tensors(states):
    result = batch(states,"cuda")
    assert all(t.is_cuda for t in result)
    return result
