"""Удержание и смена пройденных задач на одних и тех же 40 отложенных геометриях."""
from collections import Counter
from pathlib import Path

from family_report import HERE, read, sha

ROOT=HERE/"family-frontier"
BANDS=("d2","d4","d8","d16","d32","native")


def compare(folders,band,cases):
    sequences={name:[] for name in cases}
    pairs=[]
    prev=None
    for folder in folders:
        rides=read(folder/"frontier-probe"/band/"rides.json")
        assert len(rides)==len(cases) and {r["name"] for r in rides}==set(cases)
        current={r["name"] for r in rides if r["status"]=="SUCCESS"}
        assert len(current)==read(folder/"frontier-probe.json")["scores"][band]["wins"]
        for name,sequence in sequences.items():
            sequence.append(int(name in current))
        pairs.append(dict(folder=folder.relative_to(HERE).as_posix(),wins=len(current),gained=len(current-prev) if prev is not None else 0,
                          lost=len(prev-current) if prev is not None else 0,
                          service_required=sum(cases[name]["service_required"] for name in current),
                          first_detour=sum(cases[name]["initial_detour"] for name in current)))
        prev=current
    categories={}
    for name,sequence in sequences.items():
        key="always" if all(sequence) else ("sometimes" if any(sequence) else "never")
        c=categories.setdefault(key,Counter())
        c.update(tasks=1,service_required=int(cases[name]["service_required"]),
                 initial_detour=int(cases[name]["initial_detour"]),mandatory_service_detour=int(cases[name]["service_adds_distance"]))
    return dict(blocks=len(folders),categories=categories,pairs=pairs,by_map=sequences,
                ever=sum(any(s) for s in sequences.values()),retained_at_end=sum(s[0] and s[-1] for s in sequences.values()))


def main():
    stops=read(ROOT/"complete.json")
    data=read(ROOT/"map-difficulty.json")
    baseline=HERE/"baselines/grpo-95002"
    result={}
    for variant in ("family-frontier","family-fixed-r2"):
        parent=HERE/"runs"/f"grpo-g4-grpo-s95002-{variant}"
        folders=sorted((f.parent for f in parent.glob("*/frontier-probe.json")),key=lambda p:int(p.name))
        assert int(folders[-1].name)==stops["last_budget"]
        for band in BANDS:
            cases=data["bands"][band]["heldout"]["cases"]
            report=compare([baseline,*folders],band,cases)
            result.setdefault(variant,{})[band]=report
        band=result[variant]["d16"]
        print(variant,band["categories"],"ever",band["ever"],"last",band["pairs"][-1],flush=True)
    file=ROOT/"mastery-stability.json"
    out=dict(difficulty=sha(ROOT/"map-difficulty.json"),script=sha(Path(__file__)),arms=result)
    if file.exists():
        assert read(file)==out
    else:
        import json
        file.write_text(json.dumps(out,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
