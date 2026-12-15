"""Покрытие dev между замороженными политиками. Считаются только полные отдельные заезды."""
from collections import Counter
import json
from pathlib import Path

from family_report import HERE, read, sha


def main():
    hits=Counter()
    common=None
    points=[]
    for file in sorted((HERE/"runs").glob("*/*/summary.json")):
        result=read(file)
        folder=file.parent
        tape=folder/"dev/rides.json"
        records=read(tape)
        names={r["name"] for r in records}
        assert len(records)==len(names)==100
        assert common is None or names==common
        common=names
        winners=[r["name"] for r in records if r["status"]=="SUCCESS"]
        assert len(winners)==result["dev"]
        hits.update(winners)
        points.append(dict(weights=result["weights"],tape=sha(tape),dev=result["dev"]))
    n=len(points)
    histogram=Counter(hits[name] for name in common)
    histogram={str(k):v for k,v in sorted(histogram.items())}
    report=dict(snapshots=n,max_single_policy=max(p["dev"] for p in points),
                ever_finished_by_any=len(hits),never_finished=len(common)-len(hits),histogram=histogram,
                exact_point_set=points,script=sha(Path(__file__)))
    folder=HERE/"coverage"
    folder.mkdir(exist_ok=True)
    file=folder/f"through-{n}.json"
    if file.exists():
        assert read(file)==report
    else:
        temp=file.with_suffix(".tmp")
        temp.write_text(json.dumps(report,indent=2),encoding="utf-8")
        temp.replace(file)
    print({k:v for k,v in report.items() if k not in ("histogram","exact_point_set")},flush=True)


if __name__=="__main__":
    main()
