"""Исполнить впервые разрешённый отложенными картами переход на дальнюю дистанцию."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys

import torch
import long_achieved_study as distance
import measure
import night
from family_report import publish
from pooled_groups import fit_pooled
from protocol import HERE, SEED, course, digest, read
from replay_leader import replay

OUT = HERE / "distance-after-gate"
ROOT = HERE / "runs/grpo-g4-achieved34-distances-s95002-long-achieved-adaptive"
PARENT = ROOT / "262144"
ORIGIN = "distance-gate29"
ARMS = ("adaptive", "near")


def register():
    parent = read(PARENT/"summary.json")
    points = read(distance.OUT/"complete.json")["outcomes"]
    warm = [r for r in points if r["origin"]==distance.WARM and r["course"]=="adaptive"]
    assert len(warm)==4 and all(r["far_per_six"]==0 for r in warm)
    assert [distance.next_mix(0,r["held"]) for r in warm]==[0,0,0,5]
    assert parent["weights"]==warm[-1]["weights"]==digest(PARENT/"weights.pt") and parent["dev"]==29
    spec = dict(driver=digest(Path(__file__)), source=digest(PARENT/"summary.json"), weights=parent["weights"],
                state=digest(ROOT/"state.pt"), tape=digest(ROOT/"groups.jsonl"), original=digest(distance.OUT/"complete.json"),
                bank=digest(distance.OUT/"train.json"), probe=digest(distance.OUT/"probe.json"),
                code={n:digest(HERE/n) for n in ("long_achieved_study.py","pooled_groups.py","objectives.py","night.py")},
                device="cuda", G=4, starts=16, seed=SEED, new_budgets=[16384,65536,131072], inherited_commands=parent["commands"],
                design="Same final adaptive source, its exact Adam moments, RNGs and next family/parent draws. Original rule "
                "first reached its far-goal gate on the LAST old budget, with 11/16 near and 10/16 far. Compare the next "
                "adaptive block actually starting with five far goals per six paired starts to a near-only continuation. "
                "Recompute the original adaptive rule after each held16 probe. Count only the new commands and updates. "
                "Both arms receive 16384 and 65536 extra commands. Extend both to 131072 if either dev reaches 32 or adaptive "
                "beats near by at least two far held pairs at the same budget. If any branch exceeds the series leader 34, "
                "repeat both from the same weights and optimizer, with a second seed and fresh schedules, through peak budget. "
                "Report exact far exposure, stage and paired native dev finishes. Frozen ordinary native dev50 is verified immediately.")
    course.register(OUT/"registration.json",spec)
    return spec


def state(spec):
    ck = torch.load(ROOT/"state.pt",map_location="cpu",weights_only=False)
    s = read(PARENT/"summary.json")
    weights = torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"]
    assert all(ck[k]==s[k] for k in ("commands","updates","groups"))
    assert all(torch.equal(v,ck["net"][k]) for k,v in weights.items())
    assert ck["tape"]==(ROOT/"groups.jsonl").stat().st_size and digest(ROOT/"state.pt")==spec["state"]
    assert ck["adam"]["state"] and len(ck["cuda"])>0 and ck["schedule"].far==0
    return ck


def check():
    torch.set_num_threads(1)
    spec = register()
    ck = state(spec)
    sched = [deepcopy(ck["schedule"]) for _ in ARMS]
    for s,k in zip(sched,(5,0),strict=True):
        s.begin_block({"far_per_six":k})
    parents = {v:k for k,bands in read(distance.OUT/"pairs.json")["train"].items() for v in bands.values()}
    far = [0,0]
    paired = 0
    for i in range(600):
        pos = sched[0].i%10
        draws = [s.next() for s in sched]
        if pos<6:
            assert parents[draws[0][0]]==parents[draws[1][0]]
            paired += 1
            for j,(_,band) in enumerate(draws):
                far[j] += band=="far"
        elif pos != 9:
            assert draws[0]==draws[1]
        if i%3==0:
            for s,(t,_) in zip(sched,draws,strict=True):
                s.weak.add(t)
    assert paired==360 and far==[300,0]
    proof = replay(PARENT)
    course.register(OUT/"check.json",dict(code=spec["driver"],source_replay=proof["weights"],matched_parent_starts=paired,
                    far_draws=far,restored_commands=ck["commands"],restored_updates=ck["updates"],source_dev=proof["dev"]))
    print("Distance course opens at",ck["commands"],"commands",far,"source",proof["dev"],flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    spec = register()
    assert torch.cuda.is_available() and spec["driver"]==read(OUT/"check.json")["code"]
    torch.set_num_threads(1)
    ck = state(spec)
    pool = distance.bank()
    rows = {r["task_id"]:r for group in pool.values() for r in group}
    old_init = measure.initialize
    def initialize(origin,seed):
        assert origin==ORIGIN
        learner = old_init("grpo",seed)
        learner.net.load_state_dict(ck["net"])
        learner.optim.load_state_dict(deepcopy(ck["adam"]))
        if seed==SEED:
            learner.rng.setstate(ck["rng"])
            torch.set_rng_state(ck["cpu"])
            torch.cuda.set_rng_state(ck["cuda"])
        return learner
    def schedule(pools,seed):
        return deepcopy(ck["schedule"]) if seed==SEED else distance.PairedDistanceSchedule(pools,seed)
    points = []
    mix = {}
    def point(a,seed,b):
        k = mix.get(seed,5) if a=="adaptive" else 0
        cfg = dict(read(PARENT/"summary.json")["config"], origin=ORIGIN, seed=seed, course="post-gate-"+a,
                   far_per_six=k, budget=b, source_weights=spec["weights"],source_state=spec["state"])
        with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
            r = night.run(cfg,pool,rows,schedule)
        assert read(HERE/"baselines"/f"{ORIGIN}-{seed}"/"dev/rides.json")==read(PARENT/"dev/rides.json")
        if r["dev"]>=50:
            night.verify_candidate(cfg,r)
            publish()
            return
        folder = HERE/"runs"/night.key(cfg)/str(b)
        held = distance.probe(folder)
        if a=="adaptive":
            mix[seed] = distance.next_mix(k,held)
        publish()
        exposure = read(folder/"tape-audit.json")["by_pool"]
        points.append(dict(arm=a,seed=seed,budget=b,far_per_six=k, far_groups=exposure.get("far",{}).get("groups",0),
                      near_groups=exposure.get("near",{}).get("groups",0),dev=r["dev"],stage=r["stage"],held=held,
                      commands=r["commands"],updates=r["updates"],weights=r["weights"]))
    amounts = spec["new_budgets"]
    for b in amounts:
        if b==amounts[-1]:
            delta = lambda b: [next(r["held"]["far"]["wins"] for r in points if r["budget"]==b and r["arm"]==a) for a in ARMS]
            if max(r["dev"] for r in points)<32 and not any(x-y>=2 for x,y in map(delta,amounts[:2])):
                break
        for a in ARMS:
            point(a,SEED,b)
            if (HERE/"verified-target.json").exists():
                return
    best = max(points,key=lambda r:(r["dev"],r["stage"],-r["budget"]))
    if best["dev"]>34:
        for b in amounts:
            for a in ARMS:
                point(a,SEED+1,b)
                if (HERE/"verified-target.json").exists():
                    return
            if b==best["budget"]:
                break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),points=points))


if __name__ == "__main__":
    if sys.argv[1:]==["--check"]:
        check()
    else:
        main()
