"""Reconcile recorded E-0023 traces; no environment instantiation or policy calls."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
DEV = HERE.parents[1] / "results/E-0018/data/dev.jsonl"
DEV_SHA = "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
SEEDS = (230301, 230302, 230303, 230304)
OFFSETS = ((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
SNAPSHOTS = ("S03-08","S03-16","S03-24")


def lines(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8").splitlines()]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def geometry(row):
    grid = row["grid"]
    h,w = len(grid),len(grid[0])
    start = next((x,y) for y,s in enumerate(grid) for x,t in enumerate(s) if t=="A")
    marked = sum(1 << (y*w+x) for y,s in enumerate(grid) for x,t in enumerate(s) if t in "FR")
    windows = {(x,y): sum(((1 << (min(w,x+2)-max(0,x-1))) - 1) << (j*w+max(0,x-1))
                          for j in range(max(y-1,0),min(y+2,h)))
               for y,s in enumerate(grid) for x,t in enumerate(s) if t!="#"}
    return start, marked | windows[start], windows


def analyze_trace(trace, layout):
    (x,y), memory, windows = layout
    visits = {(x,y)}
    same = longest = repeats = reveals = 0
    for action in trace:
        dx,dy = OFFSETS[int(action)]
        x,y = x+dx,y+dy
        fresh = memory | windows[x,y]
        if fresh != memory:
            reveals += 1
            same = 0
            visits = {(x,y)}
            memory = fresh
        else:
            same += 1
            longest = max(longest,same)
            repeats += (x,y) in visits
            visits.add((x,y))
    return dict(longest_no_reveal=longest,repeats_without_reveal=repeats,
                terminal_no_reveal=same,revealing_moves=reveals)


def grouped(rows):
    reasons = Counter(r["status"] for r in rows)
    wins = [r for r in rows if r["success"]]
    return dict(n=len(rows), successes=len(wins), statuses=dict(reasons),
                total_steps=sum(r["steps"] for r in rows), successful_steps=sum(r["steps"] for r in wins),
                terminal_cycles=sum(bool(r["terminal_cycle"]) for r in rows),
                failed_with_repeats=sum(not r["success"] and r["repeats_without_reveal"]>0 for r in rows),
                failed_tail_at_least_12=sum(not r["success"] and r["terminal_no_reveal"]>=12 for r in rows),
                mean_longest_no_reveal=statistics.mean(r["longest_no_reveal"] for r in rows),
                repeated_positions=sum(r["repeats_without_reveal"] for r in rows),
                mean_new_moves=statistics.mean(r["revealing_moves"] for r in rows),
                families={f:sum(r["success"] for r in rows if r["family"]==f)
                          for f in sorted({r["family"] for r in rows})})


def paired(before,after):
    a,b = [{r["name"]:r for r in data} for data in (before,after)]
    if len(a)!=100 or set(a)!=set(b):
        raise ValueError("Invalid pairing")
    gain=[n for n in a if b[n]["success"]>a[n]["success"]]
    loss=[n for n in a if b[n]["success"]<a[n]["success"]]
    both_won=[n for n in a if a[n]["success"] and b[n]["success"]]
    return dict(gained=gain,lost=loss,net=len(gain)-len(loss),both_won=len(both_won),
                paired_winner_step_delta=sum(b[n]["steps"]-a[n]["steps"] for n in both_won))


def main():
    if digest(DEV)!=DEV_SHA:
        raise ValueError("dev hash mismatch")
    lookup={r["name"]:geometry(r) for r in lines(DEV)}
    groups,stats,pairs = {},{},{}
    out_path=HERE/"trace-diagnostics.jsonl"
    with out_path.open("w",encoding="utf-8") as diagnostics:
        for phase in ("S00","S01",*SNAPSHOTS):
            folder=RUNS/phase
            summary=json.loads((folder/"summary.json").read_text())
            for name,expected in summary["artifacts"].items():
                if digest(folder/name)!=expected:
                    raise ValueError(f"{phase}/{name} hash mismatch")
            group={}
            for row in lines(folder/"episodes.jsonl"):
                features=analyze_trace(row["moves"],lookup[row["name"]])
                row.update(features)
                diagnostics.write(json.dumps(dict(phase=phase,name=row["name"],seed=row["seed"],**features))+"\n")
                group.setdefault(row["seed"],[]).append(row)
            stats[phase]={str(k):grouped(v) for k,v in group.items()}
            groups[phase]=group
    for phase in ("S01",*SNAPSHOTS):
        for seed in SEEDS:
            pairs[f"S00_to_{phase}_{seed}"]=paired(groups["S00"][None],groups[phase][seed])
            if phase!="S01":
                pairs[f"S01_to_{phase}_{seed}"]=paired(groups["S01"][seed],groups[phase][seed])
    avg={}
    for phase in stats:
        members=list(stats[phase].values())
        avg[phase]={k:statistics.mean(v[k] for v in members) for k in ("successes","terminal_cycles",
              "failed_with_repeats","failed_tail_at_least_12","mean_longest_no_reveal","total_steps","successful_steps")}
    winner=max(SNAPSHOTS,key=lambda k:(avg[k]["successes"],-avg[k]["successful_steps"],-int(k[-2:])))
    step=int(winner[-2:])
    weights=RUNS/"S02T"/f"step-{step:02}.pt"
    for phase in ("S02P","S02T"):
        folder=RUNS/phase
        for name,expected in json.loads((folder/"summary.json").read_text())["artifacts"].items():
            if digest(folder/name)!=expected:
                raise ValueError(f"{phase}/{name} hash mismatch")
    reference=json.loads((RUNS/winner/"manifest.json").read_text())["weights_sha256"]
    if digest(weights)!=reference:
        raise ValueError("Selected weights differ")
    result=dict(selected=winner,primary_seed=SEEDS[0],weights=str(weights.relative_to(HERE)),weights_sha256=reference,
                mean=avg,seeds=stats,paired=pairs,diagnostics_sha256=digest(out_path))
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:[v["successes"] for v in stats[k].values()] for k in stats}))
    print(winner,avg[winner])


if __name__=="__main__":
    main()
