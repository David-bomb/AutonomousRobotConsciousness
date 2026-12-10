from common import HERE,RUNS,lines,read,reference,save,sha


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


def main():
    phases=("P04a","P04b","P04c")
    phase,counts,steps,common=rank_snapshots(phases)
    meta=read(RUNS/phase/"manifest.json")
    source=HERE/meta["source"]
    if sha(source)!=meta["weights"]:
        raise ValueError("Selected weights differ")
    data=dict(phase=phase,weights=meta["source"],sha256=meta["weights"],score=counts[phase],
              all_scores=counts)
    out=HERE/"selection.json"
    if out.exists() and read(out)!=data:
        raise RuntimeError("Prior selection differs")
    if not out.exists():
        save(out,data)
    print(data,"common maps",len(common),"steps",steps)


if __name__=="__main__":
    main()
