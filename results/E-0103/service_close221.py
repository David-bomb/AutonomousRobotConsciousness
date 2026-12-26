"""Сверка досрочного завершения фазы 221 по целевому результату. Сохраняет отдельные квитанции."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import torch

from protocol import DEV, HERE, course, digest, read
from verify_series import evaluate
from resume_audit_20261213 import costs, events
from service_skills_maps import freeze
from replay_leader import replay
from night import key
from review_revision import original_digest

FOLLOW=HERE/"service-followup"
AUDIT=FOLLOW/"audit"
TARGET=HERE/"verified-target.json"
ROOT=HERE/"axisstart49"
N=221


def verify_transition():
    roster=read(HERE/"phase-roster.json")
    entry=roster[N-1]
    _,marker,script=entry
    assert marker=="axisstart49/complete.json"and script=="service_axisstart49.py"
    assert TARGET.exists() and not (HERE/marker).exists()
    tx=list(events(HERE/"queue-upgrade/transitions.jsonl"))
    start,end=tx[-2:]
    assert start["event"]=="begin"and end["event"]=="end"
    assert start["marker"]==end["marker"]==marker and end["receipt"]==digest(TARGET)
    cfg=read(ROOT/"registration.json")
    reg=read(ROOT/"admission.json")
    assert reg["time"]<=start["time"]<=end["time"] and reg["entry"]==entry and reg["index"]==N
    assert read(ROOT/"roster-before.json")==roster[:N-1] and digest(ROOT/"roster-before.json")==reg["previous"]
    sha=lambda a:hashlib.sha256((json.dumps(a,ensure_ascii=False,indent=2)+"\n").encode()).hexdigest()
    assert sha(roster[:N])==reg["roster"]
    assert start["roster"]==end["roster"]in {sha(roster[:i]) for i in range(N,len(roster)+1)}
    assert digest(ROOT/"check.json")==reg["check"]and digest(ROOT/"registration.json")==reg["registration"]
    assert cfg["driver"]==start["code"]==end["code"]==digest(HERE/script)
    if any(v!=original_digest(HERE/k) for k,v in cfg["code"].items()):
        raise ValueError("Phase 221 sources differ from the archived registration")
    assert digest(DEV)==read(HERE/"data-check.json")["dev"]
    return start["time"],end["time"],roster


def measurements(lo,hi):
    return [v for v in events(HERE/"events.jsonl")if lo<=v["time"]<=hi and
            v["event"]in ("measured","weight-head-measured","elite-donor-measured")]


def close():
    lo,hi,roster=verify_transition()
    log=measurements(lo,hi)
    target=read(TARGET)
    chosen=HERE/"runs"/key(target["cfg"])/str(target["cfg"]["budget"])
    assert target["dev"]>=50 and target["n"]==100 and target["bank"]==digest(DEV)
    assert target["weights"]==digest(chosen/"weights.pt") and target["tape"]==digest(chosen/"dev/rides.json")
    nominations=read(ROOT/"nominations.json")
    pool=nominations["nominees"]
    stage={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"]for x in course.assess_rows("dev")},"stage":set(stage)}
    assert len(ids["dev"])==len(ids["stage"])==100
    online={}
    prepared={}
    last={}
    totals=Counter()
    for event in log:
        ref=event["folder"]
        assert ".."not in Path(ref).parts and not Path(ref).is_absolute()
        folder=HERE/ref
        assert folder.is_relative_to(HERE)
        summary=read(folder/"summary.json")
        assert evaluate(folder,summary,ids,stage)==event["weights"]==summary["weights"]
        assert event["dev"]==summary["dev"] and event["stage"]==summary["stage"]
        is_online=event["event"]=="measured"
        detail=dict(weights=summary["weights"],dev=summary["dev"],stage=summary["stage"],online=is_online,
                    tapes={k:digest(folder/k/"rides.json")for k in ids})
        if is_online:
            cfg=summary["config"]
            assert folder.parent.parent==HERE/"runs" and key(cfg)==folder.parent.name
            assert cfg["source_weights"]==pool[cfg["origin"]]["weights"]
            assert cfg["method"]=="grpo"and cfg["group"]==4 and cfg["learning_rate"]==.000025
            assert summary["initial_dev"]==pool[cfg["origin"]]["dev"]
            a=read(folder/"tape-audit.json")["train"]
            assert all(a[k]==summary[k]for k in ("commands","groups"))
            assert a["rides"]==a["groups"]*cfg["group"]
            profile=read(folder/"reward-profile.json")["quarters_by_commands"]
            assert sum(q["rides"]for q in profile if q)==a["rides"]
            detail["mean_return"]=sum(q["total_return"]for q in profile if q)/a["rides"]
            assert ref not in online
            online[ref]=detail
            last[folder.parent]=summary
        else:
            assert event["event"]=="weight-head-measured"and folder.parent.parent==ROOT
            assert event["updates"]==0 and summary["step"]==0 and ref not in prepared
            assert pool["axisstart49-"+folder.parent.name+"-0"]["weights"]==summary["weights"]
            prepared[ref]=detail
        if detail["dev"]>=49:
            saved=replay(folder)
            assert saved["all_records_equal"] and saved["n"]==100 and saved["verifier"]==original_digest(HERE/"replay_leader.py")
            assert saved["commands"]==sum(t["steps"]for t in read(folder/"dev/rides.json"))
            detail["commands_verified"]=saved["commands"]
    assert len(prepared)==len(pool)==len(nominations["points"])
    assert next(reversed(online))==chosen.relative_to(HERE).as_posix()
    best=max(v["dev"]for v in online.values())
    assert best==target["dev"]and sum(v["dev"]>=50 for v in online.values())==1
    expenses={}
    for folder,s in last.items():
        stat=costs(folder,s,{})
        expenses[folder.relative_to(HERE).as_posix()]=stat
        totals.update(stat)
    totals.update(branches=len(last),online=len(online),preparatory=0,prep_updates=0,prep_runs=0)
    previous=read(AUDIT/"through-220.json")
    assert set(previous["phases"])=={str(n)for n in range(80,N)}
    aggregate=Counter()
    for n,h in previous["phases"].items():
        f=AUDIT/f"phase-{n}.json"
        assert digest(f)==h
        old=read(f)
        aggregate.update(old["counts"])
        assert not set(old["expenses"]).intersection(expenses)
    assert aggregate==previous["counts"]
    assert read(FOLLOW/"goal221/online.json")["weights"]==target["weights"]
    report=dict(code=digest(Path(__file__)),checks=original_digest(HERE/"resume_audit_20261213.py"),phase=N,start=lo,end=hi,
        admission=digest(ROOT/"admission.json"),marker=digest(TARGET),actual_marker=TARGET.name,reason="verified-target",
        best_online_dev=best,points=online,counts=totals,expenses=expenses,prepared_without_optimizer=prepared,
        previous=digest(AUDIT/"through-220.json"),verified=digest(FOLLOW/"goal221/online.json"),
        evaluated_arms=len(online),planned_arms=len(pool)*len(read(ROOT/"registration.json")["online"]),
        repeat_rule="If best above 48 and no verified target, compare to reference on a second seed.")
    # Preserve the identity of the verifier that produced the original receipt.
    receipt=AUDIT/f"phase-{N}.json"
    if receipt.exists():
        if dict(report,code=original_digest(Path(__file__)))!=read(receipt):
            raise ValueError("Phase 221 verification differs from the archived receipt")
    else:
        freeze(receipt,report)
    aggregate.update(totals)
    updated={**previous["phases"],str(N):digest(AUDIT/f"phase-{N}.json")}
    freeze(AUDIT/f"through-{N}.json",dict(phases=updated,counts=aggregate,note="Phases 80-221 up to the verified "
        "target, no extrapolation to missing branches or requested budgets. Non-gradient syntheses, evaluations "
        "and offline analyses have separate receipts."))
    print("verified-target",len(prepared),len(online),dict(totals),"queued at close",len(roster)-N)
    print("total",dict(aggregate))


if __name__=="__main__":
    assert sys.argv[1:]==[]
    torch.set_num_threads(1)
    with torch.inference_mode():close()
