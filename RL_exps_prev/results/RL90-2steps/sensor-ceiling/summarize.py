"""Сводка парных физических абляций, включая все неудачи и проверку действий по карте."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import zipfile

from run import ARMS, ORDER_ARMS, HERE, DIP, load_rows, save
sys.path.insert(0,str(HERE.parent/"verify"))
from audit import Replay


def first(r):
    return min(r["first"],key=r["first"].get,default="none")


def complete(r):
    return r["outcome"]=="SUCCESS"


def verify(row,record):
    actions=bytes.fromhex(record["actions"])
    assert hashlib.sha256(actions).hexdigest()==record["actions_sha256"]
    replay=Replay(row)
    for a in actions:
        replay.advance(a)
    assert replay.status!="RUNNING" and (replay.status,replay.steps,replay.first,replay.refuels,replay.repairs,
            [*replay.xy,replay.f,replay.hlt])==(record["outcome"],record["steps"],record["first"],record["refuels"],
            record["repairs"],record["terminal"]),(row["name"],record)


def main():
    arms=ARMS+ORDER_ARMS
    rows=load_rows()
    results={arm:[] for arm in arms}
    archive=HERE/"paired-episodes.zip"
    previous={}
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            previous={name:z.read(name) for name in z.namelist()}
    files={}
    for row in rows:
        for folder,keys in (("episodes",ARMS),("order-episodes",ORDER_ARMS)):
            p=HERE/folder/(row["name"]+".json")
            name=p.relative_to(HERE).as_posix()
            files[name]=p.read_bytes() if p.is_file() else previous[name]
            data=json.loads(files[name])
            assert data["id"]==row["name"] and data["geometry"]==row["geometry"] and set(data["arms"])==set(keys)
            for arm,rec in data["arms"].items():
                verify(row,rec)
                results[arm].append(rec)
    by_arm={}
    for arm,batch in results.items():
        paired=list(zip(results["observed"],batch,strict=True))
        by_arm[arm]=dict(
            n=len(batch),outcomes=dict(Counter(r["outcome"] for r in batch)),
            first=dict(Counter(first(r) for r in batch)),reached_F=sum("F" in r["first"] for r in batch),
            reached_R=sum("R" in r["first"] for r in batch),reached_both=sum(len(r["first"])==2 for r in batch),
            failed_stage=dict(Counter(str(len(r["first"])) for r in batch if not complete(r))),
            by_tier={tier:sum(complete(r) for row,r in zip(rows,batch) if row["tier"]==tier)
                     for tier in ("H1","H2","H3","H4")},
            rescued=[row["name"] for row,(base,other) in zip(rows,paired) if not complete(base) and complete(other)],
            lost=[row["name"] for row,(base,other) in zip(rows,paired) if complete(base) and not complete(other)],
            first_outcome_pairs=dict(Counter(first(a)+"/"+first(b) for a,b in paired)),
            finish_outcome_pairs=dict(Counter(a["outcome"]+"/"+b["outcome"] for a,b in paired)),
            first_disagrees_teacher=sum(first(a)!=first(b) for a,b in zip(batch,results["teacher-all"])),
            median_steps=median(r["steps"] for r in batch),steps=sum(r["steps"] for r in batch),
            changes=sum(r["changed_sign_decisions"] for r in batch),teacher_steps=sum(r["teacher_steps"] for r in batch))
    pair_counts={}
    for a,b in [("true-F","true-FR"),("true-R","true-FR"),("true-FR","true-FR-oracle-order"),
                ("teacher-first","teacher-two"),("teacher-two","teacher-all")]:
        pair_counts[a+" -> "+b]=dict(Counter(("win" if complete(x) else "loss")+"/"+("win" if complete(y) else "loss")
            for x,y in zip(results[a],results[b])))
    if previous:
        assert previous==files,"Архив и сырые поездки расходятся"
    else:
        tmp=archive.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name,raw in sorted(files.items()):
                info=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
                info.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(info,raw)
        tmp.rename(archive)
    paths=[DIP/"results/RL-2steps/shared/teacher.py",DIP/"maze/environment.py",
           DIP/"results/verification-rl80/wave3-conservative/model.pt",HERE/"run.py",HERE/"summarize.py",
           HERE/"lock.json",HERE/"order-lock.json",HERE.parent/"verify"/"audit.py",archive]
    output=dict(by_arm=by_arm,further_pairs=pair_counts,replayed_episodes=sum(len(b) for b in results.values()),
                replayed_actions=sum(r["steps"] for v in results.values() for r in v),
                fuel_then_goal={arm:dict(Counter(r["outcome"] for r,t in zip(results[arm],results["teacher-all"])
                                if set(t["first"])=={"F"})) for arm in arms},
                teacher_service_sequence=dict(Counter("".join(sorted(r["first"],key=r["first"].get))
                                for r in results["teacher-all"])),
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    save(HERE/"summary.json",output)
    for arm,r in by_arm.items():
        print(arm,r["outcomes"],r["first"],r["reached_both"],len(r["rescued"]),len(r["lost"]),r["failed_stage"])
    print("replayed",output["replayed_actions"],"steps")


if __name__=="__main__":
    main()
