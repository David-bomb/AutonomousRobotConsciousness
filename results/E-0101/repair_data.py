"""Контроль достижимости перемещённых стартов и сопоставимые повторы SARSA."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from course import HERE,digest,locate,read,register,wave


def inspect():
    counts={}
    for folder in ("sarsa-mixed-normal","sarsa-mixed-low","sarsa-families"):
        for file in sorted((HERE/folder).glob("b*/*-maps.json")):
            short=[r for r in read(file) if "-short" in r["name"]]
            failures=[]
            unsure=0
            for r in short:
                budget=min(r["fuel"],2*r["health"])
                if r["shortest"]<=budget:
                    continue
                unsure+=1
                grid=tuple(r["grid"])
                frontier=wave(grid,[locate(grid,"A")])
                station=next(d for (x,y),d,_ in frontier if grid[y][x] in "FR")
                if station>budget:
                    failures.append(r["name"])
            assigned=Counter()
            with (file.parent/"train.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    assigned[json.loads(line)["name"]]+=1
            counts[str(file.relative_to(HERE).as_posix())]=dict(short=len(short),direct_too_long=unsure,
                neither_goal_nor_service=len(failures),maps=failures,
                matching_draws=sum(assigned[k] for k in failures),
                total_draws_in_block=sum(assigned.values()))
    register(HERE/"feasibility-audit.json",counts)


def main():
    inspect()
    for lr in ("normal","low"):
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"course.py"),"sarsa","mixed",lr,"--variant","feasible"],check=True)
    subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"families.py"),"sarsa","feasible"],check=True)
    corrected=0
    for name in ("sarsa-mixed-normal-feasible","sarsa-mixed-low-feasible","sarsa-families-feasible"):
        for file in (HERE/name).glob("b*/*-maps.json"):
            for r in read(file):
                if "-short" in r["name"]:
                    assert r["shortest"]+1<=min(r["fuel"],2*r["health"])
                    corrected+=1
    register(HERE/"feasibility-repair.json",dict(verified_examples=corrected,code=digest(Path(__file__))))


if __name__=="__main__":
    main()
