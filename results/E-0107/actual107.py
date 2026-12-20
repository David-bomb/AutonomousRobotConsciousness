"""Restrict a hash-reference audit to train tasks actually observed through each archived budget."""
from collections import Counter, defaultdict
from pathlib import Path
import json
from core107 import H,F,G,digest,pinned,read,sha,check,bind

def main():
    old={x["task_id"]:x for pool in read(pinned(F/"achieved-goals/train.json")).values() for x in pool}
    fresh=read(pinned(G/"material/confirmed/groups-relabeled.json"))
    new={x["task_id"]:x for pool in fresh["bank"].values() for x in pool}
    native={x["task_id"] for pool in read(pinned(F/"family-frontier/train.json")).values() for x in pool}
    check(not (old.keys()&native),"Masking collision")
    for tid in old.keys()&new.keys():
        check(all(old[tid][k]==new[tid][k] for k in ("grid","fuel","health")),"Changed identity")
    by_run=defaultdict(list)
    for row in read(H/"references.json")["references"]:
        if row["source"]!="achieved_goals" or row["field"]!="config.achieved_bank":continue
        path=F/row["file"]
        check(digest(path)==row["file_sha"],"Changed config")
        by_run[path.parents[1].name].append(path.parent)
    counts=Counter()
    budgets=Counter()
    cases={}
    all_lost=set()
    accepted=set()
    examples=Counter()
    kinds=Counter()
    for name in sorted(by_run):
        points=sorted(by_run[name],key=lambda p:int(p.name))
        marks={}
        for p in points:
            summary=read(p/"summary.json")
            check(summary["config"]==read(p/"config.json")["config"],"Config")
            marks.setdefault(summary["groups"],[]).append((p,summary))
        tape=points[0].parent/"groups.jsonl"
        statuses=Counter()
        lost=set()
        found=set()
        snapshots={}
        first=None
        last=None
        import hashlib
        prefix=hashlib.sha256()
        with tape.open("rb") as f:
            for i in range(1,max(marks)+1):
                line=f.readline()
                prefix.update(line)
                g=json.loads(line)
                check(g["group"]==i,"Group")
                tid=g["task"]
                if tid in old:
                    found.add(tid)
                    check(all(x["name"]==old[tid]["name"] for x in g["rides"]),"Map ID mismatch")
                    kinds[g["kind"]]+=1
                    statuses["goal_groups"]+=1
                    if tid not in new:
                        if first is None:first=i
                        statuses["missing_groups"]+=1
                        statuses["missing_accepted"]+=int(g["accepted"])
                        lost.add(tid)
                        if g["accepted"]:accepted.add(tid)
                for p,summary in marks.get(i,[]):
                    check(g["commands"]==summary["commands"] and g["updates"]==summary["updates"],"Budget")
                    last="missing_accepted" if statuses["missing_accepted"] else "missing_not_accepted" if lost else "retained_only" if found else "no_goal_observed"
                    budgets[last]+=1
                    snapshots[p.name]=dict(groups=i,prefix=prefix.hexdigest(),summary=digest(p/"summary.json"),
                        observed=len(found),missing=len(lost),counts=dict(statuses),category=last)
        counts[last]+=1
        examples.update(statuses)
        all_lost.update(lost)
        cases[name]=dict(first_missing=first,missing=sorted(lost),category=last,budgets=snapshots)
    result=dict(by=digest(Path(__file__)),references=digest(H/"references.json"),source_count=len(old),
        retained=len(old.keys()&new.keys()),gone=len(old.keys()-new.keys()),branches=counts,budgets=budgets,
        actual_missing_tasks=len(all_lost),accepted_missing_tasks=len(accepted),kinds=kinds,groups=examples,detail=cases,
        caveat="Cumulative archived training prefixes. Accepted groups can have zero gradients. Changed eligibility does not measure a new outcome.")
    bind(H/"actual.json",result)
    print(counts,budgets,len(all_lost),len(accepted),examples,kinds)
if __name__=="__main__":main()
