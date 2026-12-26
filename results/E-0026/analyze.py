"""Reconcile MX outcomes without new policy calls."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUNS=HERE/"runs"
DEV=("MX00","MX01","MX03","MX04","MX05")
PHASES=("MX00","MX01","MX02P","MX02T","MX03","MX04","MX05")
GROUPS={"H":{"baffles"},"L":{"terraces"},"C":{"mazes","islands"}}
OFFSETS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8").splitlines()]


def rollout_cycle(r):
    if r["success"]:
        return False
    seq=r["moves"]
    for period in range(2,17):
        copies=max(4,(32+period-1)//period)
        if len(seq)<period*copies:
            continue
        pattern=seq[-period:]
        if seq[-period*copies:]==pattern*copies:
            offsets=[OFFSETS[int(i)] for i in pattern]
            if tuple(map(sum,zip(*offsets)))==(0,0):
                return True
    return False


def activations(rows):
    all_off=set()
    all_changed=set()
    stats={}
    for index,(key,target) in enumerate(GROUPS.items(),start=1):
        selected_maps,changed_maps,off_maps,off_changed=set(),set(),set(),set()
        called=changed=off=changed_off=0
        for r in rows:
            name=r["name"]
            used=sum(int(k)==index for k in r["experts"])
            diff=sum(int(k)==index and actual!=base for k,actual,base in zip(r["experts"],r["moves"],r["base_moves"],strict=True))
            called+=used
            changed+=diff
            if used:
                selected_maps.add(name)
            if diff:
                changed_maps.add(name)
            if r["family"] not in target:
                off+=used
                changed_off+=diff
                if used:
                    off_maps.add(name)
                if diff:
                    off_changed.add(name)
        all_off.update(off_maps)
        all_changed.update(off_changed)
        stats[key]=dict(called=called,changed=changed,called_maps=len(selected_maps),changed_maps=len(changed_maps),
                        non_target_called=off,non_target_changed=changed_off,non_target_maps=sorted(off_maps),
                        non_target_changed_maps=sorted(off_changed))
    return dict(by_expert=stats,distinct_non_target_calls=len(all_off),distinct_non_target_changed=len(all_changed))


def pairs(old,new):
    a,b=[{row["name"]:row for row in rows} for rows in (old,new)]
    if len(a)!=100 or set(a)!=set(b):
        raise ValueError("Incomplete pairing")
    gained=sorted(k for k in a if b[k]["success"]>a[k]["success"])
    lost=sorted(k for k in a if b[k]["success"]<a[k]["success"])
    first={}
    for k in gained+lost:
        ix=next(i for i,(l,r) in enumerate(zip(a[k]["moves"],b[k]["moves"])) if l!=r)
        first[k]=dict(command_number=ix+1,old_command=a[k]["moves"][ix],new_command=b[k]["moves"][ix],
                      old_source="IHLC"[int(a[k]["experts"][ix])],new_source="IHLC"[int(b[k]["experts"][ix])],
                      family=b[k]["family"],old_status=a[k]["status"],new_status=b[k]["status"])
    return dict(gained=gained,lost=lost,first_divergence=first,
                identical_commands=sum(a[k]["moves"]==b[k]["moves"] for k in a))


def main():
    rows={}
    outcomes={}
    entire={}
    for tag in PHASES:
        folder=RUNS/tag
        meta=read(folder/"summary.json")
        for name,expected in meta["artifacts"].items():
            if sha(folder/name)!=expected:
                raise ValueError(f"{tag}/{name} differs")
        rec=lines(folder/"episodes.jsonl")
        for r in rec:
            if r["steps"]!=len(r["moves"]) or r["reward"]!=r["success"]-.0005*min(r["steps"],150):
                raise ValueError("Trace length or reward mismatch")
        entire[tag]=dict(n=len(rec),success=sum(r["success"] for r in rec),reasons=dict(Counter(r["status"] for r in rec)))
        if tag in DEV:
            rows[tag]=rec
            outcomes[tag]=dict(**entire[tag],families=meta["families"],steps=sum(r["steps"] for r in rec),
                               success_steps=meta["successful_steps"],long_cycles=[r["name"] for r in rec if rollout_cycle(r)],
                               calls=activations(rec))
    checks={}
    for aa,bb in (("MX00","MX01"),("MX01","MX03"),("MX00","MX03"),("MX03","MX04"),("MX03","MX05")):
        checks[f"{aa}_to_{bb}"]=pairs(rows[aa],rows[bb])
    weights=RUNS/"MX02T/step-12.pt"
    if any(read(RUNS/p/"manifest.json")["source_sha256"]!=sha(weights) for p in ("MX03","MX04","MX05")):
        raise ValueError("Final weights differ")
    result=dict(selected="MX03",weights=str(weights.relative_to(HERE)),weight_sha256=sha(weights),runs=entire,
                dev=outcomes,pairs=checks,pilot=lines(RUNS/"MX02P/updates.jsonl")[0],
                identities=read(RUNS/"MX00/identity.json"))
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print([(p,x["success"],x["calls"]["distinct_non_target_calls"],x["calls"]["distinct_non_target_changed"]) for p,x in outcomes.items()])
    print([(p,len(v["gained"]),len(v["lost"])) for p,v in checks.items()])


if __name__=="__main__":
    main()
