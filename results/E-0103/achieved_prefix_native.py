"""Проверить, помогают ли уже освоенные начальные участки реально дойти до исходного финиша."""
from collections import Counter, defaultdict
from pathlib import Path

import torch
from achieved34_train import OUT as TRIPS
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from long_achieved_data import OUT as BANK
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from teacher_fork_probe import choose_many

OUT = HERE / "achieved-prefix-native"


@torch.inference_mode()
def trial(net, row, prefixes):
    alive, envs, output = [], {}, {}
    for arm, tape in prefixes.items():
        env = course.CourseRide(row)
        used = 0
        terminal = False
        for a in tape:
            used += 1
            terminal = env.step(int(a))[1]
            if terminal:
                break
        envs[arm] = env
        output[arm] = dict(prefix_used=used, proposed=len(tape), ended_in_prefix=terminal)
        if not terminal:
            alive.append(arm)
    cache = {}
    while alive:
        views = [envs[a].view() for a in alive]
        choose_many(net, views, cache)
        alive = [a for a,v in zip(alive,views,strict=True) if not envs[a].step(cache[v])[1]]
    for arm,env in envs.items():
        r = env.record()
        assert r["commands"].startswith(prefixes[arm][:output[arm]["prefix_used"]])
        assert r["name"] == row["name"] and r["steps"] == len(r["commands"])
        output[arm]["record"] = r
    return output


def main():
    torch.set_num_threads(1)
    parents = {r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    inventory = read(BANK/"inventory.json")["cases"]
    pairs = read(BANK/"pairs.json")["train"]
    tasks = {r["task_id"]:r for v in read(BANK/"train.json").values() for r in v}
    old = set(read(HERE/"native-archive-256/result.json")["best"])
    old.update(read(HERE/"second-observed-reversal/result.json")["best"])
    old.update(read(HERE/"observed-eight-actions/result.json")["best"])
    sources = {}
    staged = {}
    for band in ("near","far"):
        logs = {}
        for p in sorted((BANK/"baseline/online34/train"/band).glob("*.json")):
            sources[p.relative_to(BANK).as_posix()] = digest(p)
            for r in read(p):
                assert r["name"] not in logs
                logs[r["name"]] = r
        assert len(logs) == len(pairs)
        staged[band] = logs
    spec = dict(driver=digest(Path(__file__)), pairs=digest(BANK/"pairs.json"), inventory=digest(BANK/"inventory.json"),
                prepared_goal_rides=sources, donor=digest(PARENT/"weights.pt"), native=digest(TRIPS/"result.json"),
                archives={s:digest(HERE/s/"result.json") for s in ("native-archive-256","second-observed-reversal","observed-eight-actions")},
                design="All 442 native TRAIN parents with an already documented near/far pair on one own trace. "
                "For each altered goal take either the frozen online34 policy's entire prior greedy action string "
                "(including its failures) or the recorded online28 witness reaching that same cell. Execute those "
                "commands on the ORIGINAL unmodified task starting from A; stop immediately at any original terminal. "
                "If still alive, release control to the unchanged online34 actor looking at ordinary original B. "
                "No state reset, teleportation, resource refill, planner, privilege or extra deployment procedure. "
                "Compare four actually executed original-task rides to the original greedy baseline and the existing original-task "
                "success archives. Extra collection only. Report duplicate prefixes, rescues, losses, coverage, added geometries, "
                "whole physical cost, and whether the original B was reached during or after the prefix. Consider a CUDA curriculum "
                "for the original goal only if at least 30 distinct originally failed parents reach B AFTER release in presence of "
                "a genuinely differing prefix across four families. Consider expanding the native success archive only for at least 12 "
                "previously unpublished native successes across four families. No held, stage or dev rides.")
    course.register(OUT/"registration.json",spec)
    net = Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt", map_location="cpu", weights_only=True)["state"])
    stats = defaultdict(Counter)
    best, rescued, added, families, duplicate = {}, set(), set(), {}, 0
    for tid, pair in sorted(pairs.items()):
        if (HERE/"verified-target.json").exists():
            return
        row = parents[tid]
        families[tid] = row["family"]
        source = BANK/"cases"/(tid+".json")
        assert digest(source) == inventory[tid]
        raw = read(source)["pair"]
        original = TRIPS/"cases"/(tid+".json")
        baseline = read(original)["greedy"]
        prefixes = {}
        for band in ("near","far"):
            assert pair[band] == raw[band]["task"]["task_id"]
            alt = staged[band][tasks[pair[band]]["name"]]
            prefixes["greedy-"+band] = alt["commands"]
            prefixes["witness-"+band] = raw[band]["record"]["commands"]
        duplicate += len(prefixes) - len(set(prefixes.values()))
        path = OUT/"cases"/(tid+".json")
        if not path.exists():
            course.register(path,dict(task=tid,baseline=digest(original),source=inventory[tid],arms=trial(net,row,prefixes)))
        d = read(path)
        assert d["task"] == tid and d["baseline"] == digest(original) and d["source"] == inventory[tid]
        bw = bool(baseline["success"])
        for arm, info in d["arms"].items():
            r = info["record"]
            won = bool(r["success"])
            used = info["prefix_used"]
            assert r["commands"][:used] == prefixes[arm][:used] and used <= r["steps"]
            changed = not baseline["commands"].startswith(r["commands"][:used])
            if not changed:
                assert r == baseline
            stats[arm].update(maps=1, baseline=bw, wins=won, rescued=won and not bw, lost=bw and not won,
                changed_prefix=changed, ended_in_prefix=info["ended_in_prefix"], wins_in_prefix=won and info["ended_in_prefix"],
                rescued_after_release=won and not bw and not info["ended_in_prefix"] and changed,
                commands=r["steps"], prefix_commands=used, services=r["refuels"]+r["repairs"])
            if won:
                if tid not in old:
                    added.add(tid)
                if not bw and not info["ended_in_prefix"] and changed:
                    rescued.add(tid)
                if tid not in best or r["steps"] < best[tid]["record"]["steps"]:
                    best[tid] = dict(arm=arm,record=r)
    nf = lambda ids: len({families[t] for t in ids})
    result = dict(registration=digest(OUT/"registration.json"), maps=len(pairs), per_arm=stats, duplicate_prefixes=duplicate,
                  rescues_after_release=len(rescued), rescue_families=nf(rescued), previous_coverage=len(old),
                  coverage_with_new=len(set(best)|old), new=sorted(added), new_families=nf(added),
                  online_probe_eligible=len(rescued)>=30 and nf(rescued)>=4,
                  archive_eligible=len(added)>=12 and nf(added)>=4, best=best)
    course.register(OUT/"result.json",result)
    print("Physical native goals after prefixes",dict(stats),"rescues after release",len(rescued),
          "new archive parents",len(added),"physical coverage",result["coverage_with_new"],flush=True)


if __name__ == "__main__":
    main()
