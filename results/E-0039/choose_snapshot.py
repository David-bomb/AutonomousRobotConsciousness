from collections import Counter
from common import BANKS,HERE,MOVES,ROOT,RUNS,Status,bank,env_for,lines,read,reference,save,sha


def source_locks(name):
    revision=read(HERE/"source-revision.json")
    if sha(HERE/name)!=revision["locks"][name]:
        raise ValueError(f"Changed original {name}")
    original=read(HERE/name)
    current=original.copy()
    for filename in ("choose_snapshot.py","devrun.py","train.py"):
        if filename=="train.py" and name=="actor-lock.json":
            continue
        current[str((HERE/filename).relative_to(ROOT))]=revision["active"][filename]
    if any(sha(ROOT/k)!=v for k,v in current.items()):
        raise ValueError(f"Changed sources for {name}")
    return original,current


def scheduled_source(phase):
    budget=read(HERE/"budget.json")
    n=budget["N"]
    previous=read(RUNS/"P03/manifest.json")
    if (budget["checkpoints"]!=[n//4,n//2,n] or previous["phase"]!="P03"
            or previous["bounds"]!=[9,n] or previous["bank"]!=BANKS["train"][1]
            or previous["lock"] not in source_locks("training-lock.json")):
        raise ValueError("Wrong P03 schedule or source lock")
    u={"P04a":n//4,"P04b":n//2,"P04c":n}[phase]
    return RUNS/"P03"/f"u-{u:04}"/"actor.pt"


def rank_snapshots(phases):
    historical=reference()
    common={name for name,r in historical.items() if r["success"]}
    successes={}
    for phase in phases:
        log=RUNS/phase/"episodes.jsonl"
        summary=read(RUNS/phase/"summary.json")
        if sha(log)!=summary["episodes_sha256"]:
            raise ValueError(f"{phase}: dev tape changed")
        rows=lines(log)
        if len(rows)!=len(historical) or {r["name"] for r in rows}!=historical.keys():
            raise ValueError(f"{phase}: dev cohort differs")
        wins={r["name"]:r["steps"] for r in rows if r["success"]}
        if len(wins)!=summary["success"]:
            raise ValueError(f"{phase}: finish count differs")
        successes[phase]=wins
        common.intersection_update(wins)
    steps={phase:sum(wins[name] for name in common) for phase,wins in successes.items()}
    counts={phase:len(wins) for phase,wins in successes.items()}
    winner=min(phases,key=lambda phase:(-counts[phase],steps[phase]))
    return winner,counts,steps,common


def verified_manifest(phase,dev):
    meta=read(RUNS/phase/"manifest.json")
    hard=phase=="P05"
    if phase=="P00":
        expected=RUNS/"P00/initial.pt"
    elif phase=="P02s":
        expected=RUNS/"P01s/u-0008/actor.pt"
    else:
        expected=HERE/verified_selection()["weights"] if hard else scheduled_source(phase)
    if (meta["phase"]!=phase or meta["hard"] is not hard or meta["dev"]!=BANKS["dev"][1]
            or meta["source"]!=str(expected.relative_to(HERE))):
        raise ValueError(f"{phase}: manifest does not match the scheduled dev evaluation")
    if meta["lock"] not in source_locks("actor-lock.json"):
        raise ValueError(f"{phase}: changed actor implementation")
    if meta["weights"]!=sha(expected):
        raise ValueError(f"{phase}: wrong frozen weights")
    if phase!="P00":
        metric=read(expected.parent/"metrics.json")
        if metric["update"]!=int(expected.parent.name[2:]) or meta["weights"]!=metric["actor_sha256"]:
            raise ValueError(f"{phase}: wrong training checkpoint")
    records=lines(RUNS/phase/"episodes.jsonl")
    report=read(RUNS/phase/"summary.json")
    if (sha(RUNS/phase/"episodes.jsonl")!=report["episodes_sha256"]
            or sum(r["success"] for r in records)!=report["success"] or len(records)!=report["n"] or len(records)!=len(dev) or {r["name"] for r in records}!=dev.keys()
            or Counter(r["status"] for r in records)!=report["terminal"]):
        raise ValueError(f"{phase}: wrong dev results")
    ref=reference()
    if (report["identical_g05"]!=sum(all(r[k]==ref[r["name"]][k] for k in ("status","moves","steps")) for r in records)
            or report["common_success_steps"]!=sum(r["steps"] for r in records if r["success"] and ref[r["name"]]["success"])
            or (phase=="P00" and report["identical_g05"]!=len(dev))):
        raise ValueError(f"{phase}: wrong comparison to G05")
    for r in records:
        if len(r["outside"])!=len(r["moves"]) or set(r["outside"])-set("01"):
            raise ValueError(f"{phase}: invalid outside mask")
        task=dev[r["name"]]
        env=env_for(task)
        for c in r["moves"]:
            if c not in "01234567" or env.status is not Status.RUNNING:
                raise ValueError(f"{phase}: invalid dev command sequence")
            env.step(MOVES[int(c)])
        if (env.status is Status.RUNNING or r["status"]!=env.status.name or r["steps"]!=env.steps
                or r["success"]!=int(env.status is Status.SUCCESS) or r["family"]!=task["family"]
                or r["refuels"]!=env.refuels or r["repairs"]!=env.repairs):
            raise ValueError(f"{phase}: wrong recorded outcome")
    return meta


def selection():
    phases=("P04a","P04b","P04c")
    phase,counts,steps,common=rank_snapshots(phases)
    dev=bank("dev")
    manifests={p:verified_manifest(p,dev) for p in phases}
    meta=manifests[phase]
    data=dict(phase=phase,weights=meta["source"],sha256=meta["weights"],score=counts[phase],
              all_scores=counts)
    return data,steps,common


def verified_selection():
    expected,_,_=selection()
    if read(HERE/"selection.json")!=expected:
        raise ValueError("Frozen selection differs from the dev winner")
    return expected


def main():
    data,steps,common=selection()
    out=HERE/"selection.json"
    if out.exists() and read(out)!=data:
        raise RuntimeError("Prior selection differs")
    if not out.exists():
        save(out,data)
    print(data,"common maps",len(common),"steps",steps)


if __name__=="__main__":
    main()
