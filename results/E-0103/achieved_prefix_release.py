"""Найти все смены штатного исхода при передаче управления на каждом шаге одной архивной поездки."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import torch
from achieved34_train import OUT as TRIPS
from achieved_prefix_native import OUT as PREVIOUS
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from long_achieved_data import OUT as BANK
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from teacher_fork_probe import choose_many

OUT = HERE / "achieved-prefix-release"


@torch.inference_mode()
def trace(net, row, near, far, baseline, prior):
    env = course.CourseRide(row)
    roots = []
    tape = far["record"]["commands"]
    assert tape.startswith(near["record"]["commands"])
    for i, a in enumerate(tape, 1):
        roots.append(env.view())
        if env.step(int(a))[1]:
            assert i == len(tape)
    cache = {}
    choose_many(net, roots, cache)
    changes = [k for k,v in enumerate(roots,1) if cache[v] != int(tape[k-1])]
    branches = {0: baseline}
    live = {}
    for k in changes:
        e = course.CourseRide(row)
        done = False
        for i,a in enumerate(tape[:k],1):
            done = e.step(int(a))[1]
            assert not done or i == k
        if done:
            branches[k] = e.record()
        else:
            live[k] = e
    active = sorted(live)
    while active:
        views = [live[k].view() for k in active]
        choose_many(net, views, cache)
        active = [k for k,v in zip(active,views,strict=True) if not live[k].step(cache[v])[1]]
    branches.update({k:e.record() for k,e in live.items()})
    indices = [0]
    for k in range(1,len(tape)+1):
        indices.append(k if k in branches else indices[-1])
        assert branches[indices[-1]]["commands"].startswith(tape[:k])
    for b,item in (("near",near),("far",far)):
        k = len(item["record"]["commands"])
        assert branches[indices[k]] == prior["witness-"+b]["record"]
    flips = []
    for k in changes:
        before, after = branches[indices[k-1]], branches[k]
        if before["success"] == after["success"]:
            continue
        assert before["commands"][:k-1] == after["commands"][:k-1] == tape[:k-1]
        assert int(before["commands"][k-1]) == cache[roots[k-1]] and int(after["commands"][k-1]) == int(tape[k-1])
        flips.append(dict(k=k, prior=indices[k-1], helpful=bool(after["success"]), changes_through_k=changes.index(k)+1))
    return dict(changes=changes, indices=indices, native_records=branches, flips=flips)


def main():
    torch.set_num_threads(1)
    prev = read(PREVIOUS/"result.json")
    assert prev["online_probe_eligible"]
    parents = {r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    inventory = read(BANK/"inventory.json")["cases"]
    spec = dict(driver=digest(Path(__file__)), initial=digest(PREVIOUS/"result.json"), archive=digest(BANK/"inventory.json"),
                actor=digest(PARENT/"weights.pt"), native=digest(TRIPS/"result.json"), device="cpu",
                design="For EVERY one of the 442 original training parents already in the near/far comparison, take the same "
                "observed native witness to the farther reached cell. For every integer prefix length k including zero, "
                "evaluate the original goal when control returns to the fixed greedy online34 actor immediately after k commands. "
                "At a prefix whose next recorded command matches native greedy, both full arms are identical; reuse the exact "
                "previous ride. At every genuine action change, run the physical original task from A to native termination. "
                "Verify all prior near/far witness-arm results including commands, stocks exhausted at the endpoint and termination. "
                "Retain positive and negative one-action contrasts at the same actual pre-action public view, and report "
                "the number of genuinely non-greedy prefix commands before the earliest rescue. No monotonicity assumption. "
                "Use these pairs in an independent original-target training design only if at least 60 rescued parents, "
                "four families, and at least 50 contrasts of each outcome sign. Development and held fixtures are excluded.")
    course.register(OUT/"registration.json",spec)
    net = Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    counts = Counter()
    first, earliest = [], []
    by_family = defaultdict(Counter)
    files = {}
    for tid, source_hash in sorted(inventory.items()):
        if (HERE/"verified-target.json").exists():
            return
        row = parents[tid]
        source = BANK/"cases"/(tid+".json")
        prev_file = PREVIOUS/"cases"/(tid+".json")
        baseline_file = TRIPS/"cases"/(tid+".json")
        prev_case = read(prev_file)
        assert source_hash == digest(source) == prev_case["source"] and prev_case["baseline"] == digest(baseline_file)
        pair = read(source)["pair"]
        base = read(baseline_file)["greedy"]
        path = OUT/"cases"/(tid+".json")
        if not path.exists():
            cases = trace(net,row,pair["near"],pair["far"],base,prev_case["arms"])
            course.register(path,dict(task=tid,prior=digest(prev_file),**cases))
        d = read(path)
        assert d["task"] == tid and d["prior"] == digest(prev_file) and d["native_records"]["0"] == base
        files[tid] = digest(path)
        flips = d["flips"]
        positive = [c for c in flips if c["helpful"]]
        rescue = not base["success"] and bool(positive)
        if rescue:
            first.append(positive[0]["changes_through_k"])
            earliest.append(positive[0]["k"])
        won = any(r["success"] for r in d["native_records"].values())
        assert bool(won) == bool(base["success"] or rescue)
        for c in (counts,by_family[row["family"]]):
            c.update(maps=1, baseline=base["success"], reached=won, rescued=rescue, has_contrast=bool(flips),
                     helpful=len(positive), harmful=len(flips)-len(positive), release_points=len(d["indices"]),
                     extra_rides=len(d["changes"]), extra_commands=sum(r["steps"] for k,r in d["native_records"].items() if k!="0"))
    gate = counts["rescued"]>=60 and sum(c["rescued"]>0 for c in by_family.values())>=4 and min(counts["helpful"],counts["harmful"])>=50
    out = dict(registration=digest(OUT/"registration.json"), counts=counts, by_family=by_family,
               one_correction=sum(n==1 for n in first), median_corrections=median(first) if first else None,
               median_first_prefix=median(earliest) if earliest else None, eligible=gate, files=files)
    course.register(OUT/"result.json",out)
    print("Release at every corrected action",dict(counts),"one correction",out["one_correction"],
          "median",out["median_corrections"],"eligible",gate,flush=True)


if __name__ == "__main__":
    main()
