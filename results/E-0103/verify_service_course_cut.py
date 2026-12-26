"""Сверить награду, физические бюджеты и охват dev к закрытию полного курса сервисных целей."""
import json
from review_revision import check_inventory
from pathlib import Path
from unittest.mock import patch
from collections import Counter

import coverage_audit
from protocol import HERE, course, digest, read
import verify_first_service_cut as previous

OUT = HERE/"through-service-course"
TAG = "through-service-course-frozen"


def capture():
    closed = read(HERE/"service-goal-holdout/complete.json")
    stop = closed["outcomes"][-1]
    key = f"runs/grpo-g4-{stop['origin']}-s{stop['seed']}-service-reached-{stop['arm']}/{stop['budget']}"
    folders = {}
    with (HERE/"events.jsonl").open(encoding="utf-8") as events:
        for line in events:
            e=json.loads(line)
            if e["event"]!="measured": continue
            k=e["folder"]
            f=HERE/k/"summary.json"
            assert k.startswith("runs/") and read(f)["weights"]==e["weights"]
            folders[k]=digest(f)
            if k==key:
                assert e["weights"]==stop["weights"]
                break
        else:
            raise RuntimeError("Closing service checkpoint missing")
    check_inventory(OUT/"inventory.json",dict(code=digest(Path(__file__)),verifier=digest(HERE/"verify_series.py"),
                    service_course=digest(HERE/"service-goal-holdout/complete.json"),cutoff=key,weights=stop["weights"],folders=folders))


def main():
    with patch.object(previous,"OUT",OUT),patch.object(previous,"TAG",TAG),patch.object(previous,"capture",capture):
        previous.main()
    files=[HERE/k/"summary.json" for k in sorted(read(OUT/"inventory.json")["folders"])]
    original=Path.glob
    def sealed(path,pattern,*args,**kwargs):
        if path==HERE/"runs" and pattern=="*/*/summary.json": return iter(files)
        return original(path,pattern,*args,**kwargs)
    with patch.object(Path,"glob",sealed):
        coverage_audit.main()
    coverage=HERE/"coverage"/f"through-{len(files)}.json"
    seen=set()
    families={}
    for r in course.assess_rows("dev"):
        families[r["name"]]=r["family"]
    counts=Counter(families.values())
    for f in files:
        seen.update(r["name"] for r in read(f.parent/"dev/rides.json") if r["success"])
    covered=Counter(families[n] for n in seen)
    assert len(seen)==read(coverage)["ever_finished_by_any"]
    profile={k:dict(maps=counts[k],ever=covered[k]) for k in sorted(counts)}
    course.register(OUT/"coverage.json",dict(audit=digest(OUT/"receipt.json"),coverage=digest(coverage),by_family=profile))
    print("Native development coverage by family",profile,flush=True)


if __name__=="__main__":
    main()
