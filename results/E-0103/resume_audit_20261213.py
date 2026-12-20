"""Сверка только закрытых фаз возобновления E-0103. Сырые ленты под защитой от перезаписи."""
from collections import Counter
import json
from pathlib import Path
import math
from protocol import DEV, HERE, course, digest, read
from verify_series import evaluate
from service_skills_maps import OUT
from hashlib import sha256
from journal_io import rows
from review_revision import original_digest
from service_skills_report import measure

START="2026-12-12T22:57:13.274260+00:00"
REPORT=HERE/"session-20261213"


def events(path):
    for rec in rows(path):
        if rec["time"]>=START:
            yield rec


def session79():
    """The original roster, its end time and the two immutable reports for that cut."""
    pins=read(HERE/"phase-code-revision.json")["session_79"]
    for name in ("through-79.json","inventory.json"):
        if digest(REPORT/name)!=pins[name]:
            raise ValueError(f"Changed historical session file: {name}")
    session=read(REPORT/"through-79.json")
    inventory=read(REPORT/"inventory.json")
    roster=read(HERE/"phase-roster.json")[:79]
    actual=sha256((json.dumps(roster,ensure_ascii=False,indent=2)+"\n").encode()).hexdigest()
    if len(roster)!=79 or actual!=session["roster"] or actual!=inventory["roster"]:
        raise ValueError("Initial phase roster differs from the frozen session")
    return roster,session,inventory


def compare(path,saved,current):
    if json.loads(json.dumps(current))!=saved:
        raise ValueError(f"Historical session no longer reproduced: {path}")


def costs(folder,s,prior):
    progress=read(folder/"progress.json")
    assert progress["device"].startswith("cuda") and progress["peak_bytes"]>0
    assert all(progress[k]==s[k] for k in ("commands","updates","groups"))
    before=prior.get(folder.relative_to(HERE).as_posix(),{})
    actual=Counter()
    for i,line in enumerate((folder/"groups.jsonl").read_bytes().splitlines(),1):
        g=json.loads(line)
        assert i==g["group"] and len(g["rides"])==s["config"]["group"]
        assert all(t["steps"]==len(t["commands"]) and t["reward"]=="log-linear-exp" and
                   (0.85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.) for t in g["rides"])
        if i<=before.get("groups",0):
            if i==before["groups"]:
                assert before["updates"]==g["updates"] and before["commands"]==g["commands"]
            continue
        wins=sum(x["success"] for x in g["rides"])
        assert wins==g["wins"]
        varied=len({x["actual_return"] for x in g["rides"]})>1
        assert varied==g["varying"]
        actual.update(groups=1,rides=len(g["rides"]),commands=sum(x["steps"] for x in g["rides"]),
                      no_success=int(wins==0),wins=wins,varied=int(varied))
        assert actual["commands"]+before.get("commands",0)==g["commands"]
    assert g["group"]==s["groups"] and g["updates"]==s["updates"] and g["commands"]==s["commands"]
    actual["updates"]=s["updates"]-before.get("updates",0)
    for k in ("commands","groups","updates"):
        assert actual[k]==s[k]-before.get(k,0)
    if s["config"].get("replay_coefficient",0)>0:
        n=0
        for path in sorted((folder/"replay-cost").glob("*.json")):
            entry=read(path)
            assert entry["before"]==n and entry["coefficient"]==s["config"]["replay_coefficient"]
            assert math.isfinite(entry["mean_positive"]) and math.isfinite(entry["mean_grpo"])
            assert entry["positive_examples"]==48*(entry["after"]-n)==96*entry["online_groups"]
            n=entry["after"]
            actual["positive_examples"]+=entry["positive_examples"]
        assert n==s["updates"]
    return actual


def main():
    assert digest(DEV)==read(HERE/"data-check.json")["dev"]
    roster,saved,_=session79()
    until=saved["phases"]["79"]["end"]
    transitions=[v for v in events(HERE/"queue-upgrade/transitions.jsonl") if v["time"]<=until]
    assert transitions[0]["time"]==START
    prior={v["branch"]:v["saved"] for v in read(HERE/"pause-20261212-1410/checkpoints.json").values()}
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    validation={x["name"]:x for values in read(OUT/"validation.json").values() for x in values}
    train={x["task_id"]:k for k,values in read(OUT/"train-pools.json").items() for x in values}
    log=[(root,v) for root in (HERE,OUT) for v in events(root/"events.jsonl") if v["time"]<=until and v["event"] in ("measured","elite-donor-measured")]
    totals=Counter()
    summary={}
    start={}
    for ev in transitions:
        index=roster.index([ev["title"],ev["marker"],ev["script"]])+1
        if ev["event"]=="begin":
            start.setdefault(index,ev["time"])
            continue
        assert ev["event"]=="end" and index not in summary
        assert ev["code"]==original_digest(HERE/ev["script"]) and ev["receipt"]==digest(HERE/ev["marker"])
        results={}
        last={}
        group=Counter()
        for root,x in log:
            if not start[index]<=x["time"]<=ev["time"]: continue
            folder=root/x["folder"]
            key=folder.relative_to(HERE).as_posix()
            assert key not in results and ".." not in folder.parts
            s=read(folder/"summary.json")
            assert evaluate(folder,s,ids,stages)==x["weights"]
            assert s["dev"]==x["dev"] and s["stage"]==x["stage"]
            entry=dict(weights=s["weights"],dev=s["dev"],stage=s["stage"],stage_skills=s["skills"],
                       tapes={k:digest(folder/k/"rides.json") for k in ids})
            if x["event"]=="measured":
                assert folder.parent.parent==root/"runs"
                a=read(folder/"tape-audit.json")["train"]
                assert all(s[k]==a[k] for k in ("commands","groups"))
                assert a["rides"]==a["groups"]*s["config"]["group"]
                if root==OUT:
                    report=measure(folder,read(folder/"service-report.json"),validation,train)
                    entry["service"]=report["validation"]["all"]["qualified"]
                group["online"]+=1
                last[folder.parent]=s
            else:
                group["prep"]+=1
                assert s["step"]==x["updates"]
            results[key]=entry
        branches={}
        for folder,s in last.items():
            b=costs(folder,s,prior)
            branches[folder.relative_to(HERE).as_posix()]=b
            group.update(b)
        group["branches"]=len(last)
        group["snapshots"]=len(results)
        totals.update(group)
        best=max(p["dev"] for p in results.values())
        summary[index]=dict(start=start[index],end=ev["time"],code=ev["code"],receipt=ev["receipt"],
                            primary=group,best_dev=best,points=results,expenses=branches)
        print(index,len(results),group["commands"],best,flush=True)
    compare(REPORT/"through-79.json",saved,dict(code=original_digest(Path(__file__)),roster=saved["roster"],counts=totals,phases=summary,
             note="Physical commands, rides and updates count only online training since resume. Preparatory fits, diagnostics, frozen evaluation and replay examples are separate."))
    print(totals,flush=True)


if __name__=="__main__":
    main()
