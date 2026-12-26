"""Pair already recorded outcomes. No policy is called and no environment is created."""
import json
from collections import Counter

from pilot import HERE, MOVES, RUNS, bank, digest, save
from maze.grid import wave


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired(before, after):
    assert before.keys()==after.keys() and len(after)==100
    up = sorted(k for k in after if after[k]["success"]>before[k]["success"])
    down = sorted(k for k in after if after[k]["success"]<before[k]["success"])
    return dict(gained=up,lost=down,delta=len(up)-len(down))


def repeated_tail(moves):
    dx, dy = zip(*(m.value for m in MOVES))
    for period in range(2,7):
        if len(moves)<period*3:
            continue
        pattern = moves[-period:]
        if (moves.endswith(pattern*3) and sum(dx[int(a)] for a in pattern)==0
                and sum(dy[int(a)] for a in pattern)==0):
            return period
    return 0


if __name__=="__main__":
    selected = json.loads((RUNS/"E20-S02/summary.json").read_text())["selected"]
    paths = [RUNS/"E20-S00/dev.jsonl",RUNS/f"E20-S02/u{selected}.jsonl",RUNS/"E20-S03/dev.jsonl"]
    pre,full,off = [{r["name"]:r for r in rows(path)} for path in paths]
    required = {}
    for _,level in bank("dev"):
        length = next(d for p,d,_ in wave(level.grid,[level.start]) if p==level.goal)
        required[level.title] = "".join(sym for sym,cap in zip("FR",(level.fuel,2*level.health)) if cap<length)
    failures = [r for r in full.values() if not r["success"]]
    blocked = [r["name"] for r in failures if repeated_tail(r["moves"])]
    unserved = [r["name"] for r in failures if any(count==0 and kind in required[r["name"]]
                for count,kind in ((r["refuels"],"F"),(r["repairs"],"R")))]
    train = rows(RUNS/"E20-S01/train.jsonl")
    updates = rows(RUNS/"E20-S01/updates.jsonl")
    rl = paired(pre,full)
    gain_required = sum(bool(required[k]) for k in rl["gained"])
    loss_required = sum(bool(required[k]) for k in rl["lost"])
    save(HERE/"paired.json",dict(selected=selected,rl=rl,proof=paired(off,full),
         rl_required=dict(gains=gain_required,losses=loss_required),
         train=dict(episodes=len(train),steps=sum(r["steps"] for r in train),
                    outcomes=dict(Counter(r["status"] for r in train)),
                    peak_allocated=max(r["peak_allocated"] for r in updates),
                    peak_reserved=max(r["peak_reserved"] for r in updates)),
         failures_with_closed_tail_at_least_three_repetitions=sorted(blocked),
         failures_without_mandatory_service=sorted(unserved),
         overlap_tail_and_unserved=sorted(set(blocked)&set(unserved)),
         outcomes_by_mandatory_service={kind:dict(n=sum(k==kind for k in required.values()),
                 success=sum(full[n]["success"] for n in required if required[n]==kind))
                 for kind in ("","F","R","FR")},outcome_hashes={str(p.relative_to(HERE)):digest(p) for p in paths}))
