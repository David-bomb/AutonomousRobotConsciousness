"""Обслуживание на 30 обязательных этапных задачах для всех измеренных снимков."""
from collections import Counter
import os
from pathlib import Path
from prove_service_detours import proof
from protocol import HERE, course, digest, read, save

def main():
    required={r["name"]:r for r in course.bank("stage") if r.get("stage") in (4,5) and r.get("required")}
    assert len(required)==30
    folders=sorted((HERE/"baselines").glob("*/summary.json"))+sorted((HERE/"runs").glob("*/*/summary.json"))
    totals={}
    ever=set()
    for summary in folders:
        root=summary.parent
        target=root/"stage/required-detours.json"
        if not target.exists():
            proof(root)
        result=read(target)
        tape=root/"stage/rides.json"
        assert result["tape"]==digest(tape)
        reached=Counter()
        for ride in read(tape):
            if ride["name"] in required:
                row=required[ride["name"]]
                if row["required"][0] in ride["services"]:
                    reached[str(row["stage"])]+=1
        forced=[r["name"] for r in result["successes"] if r["forced_detour"]]
        ever.update(forced)
        totals[root.relative_to(HERE).as_posix()]=dict(first_service_by_stage=reached,
                physical_finishes=result["stage_required_finishes"],proven=forced)
    target=HERE/"service-overview.json"
    temporary=target.with_suffix(f".{os.getpid()}.tmp")
    save(temporary,dict(n=len(totals),required=sorted(required),ever_proven=sorted(ever),by_snapshot=totals))
    temporary.replace(target)
    best=max(len(r["proven"]) for r in totals.values())
    print("snapshots",len(totals),"distinct",len(ever),"best",best,[(k,r["proven"]) for k,r in totals.items() if len(r["proven"])==best],flush=True)

if __name__=="__main__":
    main()
