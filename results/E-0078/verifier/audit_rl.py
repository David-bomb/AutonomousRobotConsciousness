"""Independently verify schedules, immutable actor weights, gains and paired comparisons."""
from collections import Counter
import math
from audit_archive import HERE, ROOT, RUN, read, rows, sha, write
import numpy as np
import torch


def paired(a,b):
    assert set(a)==set(b) and len(a)==100
    changes = {n:[a[n]["status"],b[n]["status"]] for n in a if a[n]["status"]!=b[n]["status"]}
    return dict(gained=sum(b[n]["success"]>r["success"] for n,r in a.items()),
                lost=sum(b[n]["success"]<r["success"] for n,r in a.items()), transitions=changes,
                changed_tapes=sum(b[n]["moves"]!=r["moves"] for n,r in a.items()))


def table(path):
    data = rows(path)
    assert len(data)==len({r["name"] for r in data})==100
    assert all(r["steps"]==len(r["moves"]) and (r["status"]=="SUCCESS")==bool(r["success"]) for r in data)
    return {r["name"]:r for r in data}


def load(p):
    return torch.load(p,weights_only=True,map_location="cpu")


def main():
    torch.set_num_threads(1)
    panels = read(RUN/"AM-LOCK/split.json")
    dataset = rows(ROOT/"results/E-0020/train-t01/train.jsonl")
    fit = [i for fam in panels["fit"] for i in fam]
    selection = read(RUN/"AM02/result.json")
    starts = {b:table(RUN/f"AM02/SUM-b{b:02}.jsonl") for b in (0,22,40)}
    best_b = max(starts,key=lambda b:(sum(x["success"] for x in starts[b].values()),
                                      -sum(x["steps"] for x in starts[b].values() if x["success"]),b))
    assert math.isclose(best_b / 100, selection["base_mass"])
    base = {"SUM":starts[best_b],"MAX":table(RUN/"AM02/MAX-selected.jsonl")}
    old = load(ROOT/"results/E-0041/runs/Y05/frozen.pt")
    records, chosen = {},{}
    for arm in ("SUM","MAX"):
        pilot = RUN/f"AM03p-{arm}"
        tail = RUN/f"AM03t-{arm}"
        warm = RUN/f"AM02/{arm}.pt"
        assert sha(warm) == selection["weights"][arm]
        state = load(warm)
        assert all(torch.equal(value,state["source."+key]) for key,value in old.items())
        data = rows(pilot/"episodes.jsonl") + rows(tail/"episodes.jsonl")
        updates = rows(pilot/"updates.jsonl") + rows(tail/"updates.jsonl")
        assert len(data)==384 and len(updates)==32
        names = np.random.default_rng(78003)
        strengths = []
        physical = Counter()
        for u,update in enumerate(updates,1):
            assert update["update"]==u and update["device"]=="cuda" and update["peak"]<=.45*1024**3
            expected = [dataset[i]["name"] for i in names.choice(fit,12,replace=False)]
            batch = data[(u-1)*12:u*12]
            assert [r["train"]["name"] for r in batch]==expected
            for r in batch:
                assert r["control"]["name"]==r["train"]["name"] and r["update"]==u
                for k in ("train","control"):
                    t = r[k]
                    assert len(t["moves"])==t["steps"] and t["success"]==int(t["status"]=="SUCCESS")
                    assert abs(t["reward"]-(t["success"]-.0005*min(t["steps"],200)))<1e-10
                    physical[k+"_wins"]+=t["success"]
                    physical[k+"_commands"]+=t["steps"]
                assert abs(r["advantage"]-(r["train"]["reward"]-r["control"]["reward"]))<1e-10
            strengths.append(min(update["grad"],update["weights"],update["physical"])>0)
        assert any(strengths[:len(rows(pilot/"updates.jsonl"))])
        ranks = []
        for u in (8,16,32):
            weights = tail/f"rl-{u:02}.pt"
            w = load(weights)
            assert all(torch.equal(v,w[k]) for k,v in state.items() if not k.startswith("delta."))
            change = max(float((v-w[k]).abs().max()) for k,v in state.items() if k.startswith("delta."))
            assert change>0
            results = table(RUN/f"AM04-{arm}/rl-{u:02}.jsonl")
            wins = [r for r in results.values() if r["success"]]
            ranks.append((-len(wins),sum(r["steps"] for r in wins),u,sha(weights),change))
        neg,length,u,digest,delta = min(ranks)
        selected = read(RUN/f"AM04-{arm}/selection.json")
        assert (selected["score"],selected["update"],selected["sha"])==(-neg,u,digest)
        assert sha(RUN/f"AM04-{arm}/frozen.pt")==digest
        chosen[arm] = table(RUN/f"AM04-{arm}/rl-{u:02}.jsonl")
        records[arm] = dict(paired_physical_trials=len(data)*2, real_totals=physical, updates=32,
             positive_physical_updates=sum(strengths), best_score=-neg, successful_steps=length, weights_sha=digest,
             ranks=ranks, selected_update=u, own_baseline_comparison=paired(base[arm],chosen[arm]))
    original = table(RUN/"AM00/original.jsonl")
    write("AM04-audit.json",dict(base_fraction=best_b/100, arms=records, initial_max_to_sum=paired(base["MAX"],base["SUM"]),
          final_max_to_sum=paired(chosen["MAX"],chosen["SUM"]), original_to_final_sum=paired(original,chosen["SUM"])))


if __name__=="__main__":
    main()
