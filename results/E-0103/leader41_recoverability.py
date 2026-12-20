"""Проверить, остался ли список карт для повторения актуален после смены донора 28 на 41."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch

from service_leaf_replication import WINNER as LEADER
from frontier_data import FOLDER
from service_leader41_train import OUT as TRIPS
from leader_frontier import OUT as OLD
from orientation_exploration import collect
from protocol import HERE, course, digest, read
from train_policy_drift import network

OUT = HERE / "leader41-recoverability"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    tasks = read(FOLDER / "train.json")["native"]
    old = read(OLD / "calibration-result.json")["labels"]
    source = LEADER / "weights.pt"
    proof = read(LEADER / "dev-native-cpu-replay.json")
    assert proof["dev"] == 41 and proof["weights"] == digest(source)
    assert set(old) == {row["task_id"] for row in tasks} and len(tasks)==960
    greedy = {}
    origins = {}
    for i in range(0, len(tasks), 20):
        f = TRIPS / "95002" / f"{i:04d}.json"
        origins[f.name] = digest(f)
        assert read(TRIPS/"95002/result.json")["files"][f.name]==origins[f.name]
        for r,z in zip(tasks[i:i+20],read(f),strict=True):
            assert r["name"] == z["name"]
            greedy[r["task_id"]] = z
    assert sum(r["success"] for r in greedy.values()) == 330
    course.register(OUT / "registration.json",dict(code=digest(Path(__file__)), weights=proof["weights"],
        train=digest(FOLDER / "train.json"), old=digest(OLD / "calibration-result.json"), greedy=origins,
        collector=digest(HERE / "orientation_exploration.py"), T=.25,
        design="All 960 original train starts. Keep frozen 41 native greedy outcomes. From every same A draw eight fresh "
               "T=.25 rides with the original 28 calibration's random streams and another eight with independent seeds. "
               "For the first eight label greedy-fail + any sampled finish as recoverable. Compare old28 and updated41 "
               "selection against the SECOND eight, never used to define either mask. Primary metric is the family-"
               "balanced fraction of selected original starts with a native greedy failure and at least one independent "
               "sampled finish. Also report binary contrast even without a greedy failure, and retention/new/lost sets. "
               "Consider changing the course only when all 10 families have selected maps in both masks, at least 40 "
               "maps change eligibility and independent family-macro recoverability improves by >=5 percentage points. "
               "A positive result admits a paired comparison from the same online41 at the same GRPO-family settings, "
               "with only the four targeted starts in each ten-start cycle reclassified. Keep the two uniform native, "
               "two achieved-goal, previous-skill and retry slots. No held/stage/dev trajectories enter selection."))
    net = network(source)
    labels = {}
    strata = defaultdict(lambda:defaultdict(Counter))
    counter=Counter()
    for ordinal,row in enumerate(tasks):
        assert "train" in row["name"]
        if ordinal%80==0:print("completed",ordinal,dict(counter),flush=True)
        if (HERE / "verified-target.json").exists():
            return
        tid = row["task_id"]
        f = OUT / "sampled" / (tid+".json")
        if not f.exists():
            seeds = [f"E103-family28-cal/{tid}/{i}" for i in range(8)]
            seeds += [f"E103-family41-confirm/{tid}/{i}" for i in range(8)]
            course.register(f,collect(net,row,seeds))
        tapes = read(f)
        assert len(tapes)==16 and all(z["name"]==row["name"] and z["shortest"]==row["feasible_length"] for z in tapes)
        counter.update(commands=sum(t["steps"] for t in tapes),episodes=len(tapes),wins=sum(t["success"] for t in tapes))
        old_selected = old[tid]["kind"] == "recoverable"
        base = bool(greedy[tid]["success"])
        n1 = sum(r["success"] for r in tapes[:8])
        n2 = sum(r["success"] for r in tapes[8:])
        fresh = not base and n1 > 0
        confirm = not base and n2 > 0
        kind = "greedy-finish" if base else "recoverable" if fresh else "no-finish"
        labels[tid] = dict(family=row["family"],kind=kind,sampled_wins=n1,independent_wins=n2,tape=digest(f))
        intersection = ("both" if fresh else "old-only") if old_selected else ("fresh-only" if fresh else "neither")
        keys = [intersection, "all"]
        if old_selected: keys.append("old")
        if fresh: keys.append("fresh")
        for k in keys:
            for fold in (row["family"],"all"):
                strata[k][fold].update(n=1, greedy=base, confirmation=confirm,
                                       mixed=0<n2<8, sampled_wins=n2, sampled_commands=sum(z["steps"] for z in tapes[8:]))
    fam = sorted({r["family"] for r in tasks})
    macro = {k:mean(strata[k][f]["confirmation"]/strata[k][f]["n"] for f in fam if strata[k][f]["n"])
             for k in ("old","fresh")}
    changes = strata["old-only"]["all"]["n"] + strata["fresh-only"]["all"]["n"]
    eligible = (all(strata[k][f]["n"] for k in ("old","fresh") for f in fam) and changes>=40
                and macro["fresh"]-macro["old"]>=.05)
    course.register(OUT / "result.json",dict(registration=digest(OUT / "registration.json"), labels=labels,counts=counter,
                    strata={k:dict(v) for k,v in strata.items()},family_macro=macro,changed=changes,eligible=bool(eligible)))
    print("New selective native frontier",changes,macro,bool(eligible),{k:dict(strata[k]["all"]) for k in ("old","fresh")},flush=True)


if __name__ == "__main__":
    main()
