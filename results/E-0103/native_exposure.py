"""Как часто градиент видел поездки с исходных стартов выпущенной тысячи учебных карт."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from frontier_data import FOLDER
from protocol import HERE, course, digest, read

OUT=HERE/"native-exposure"


def main():
    source=FOLDER/"train.json"
    native={r["task_id"]:r for r in read(source)["native"]}
    assert all("train" in r["name"] for r in native.values())
    index=OUT/"snapshot-list.json"
    if not index.exists():
        cutoffs=[]
        for branch in sorted((HERE/"runs").iterdir()):
            files=list(branch.glob("*/summary.json"))
            if files:
                file=max(files,key=lambda p:int(p.parent.name))
                cutoffs.append(dict(summary=file.relative_to(HERE).as_posix(),sha=digest(file)))
        course.register(index,dict(source=digest(source),native=len(native),cutoffs=cutoffs,script=digest(Path(__file__))))
    reg=read(index)
    assert reg["source"]==digest(source)
    result={}
    unions=set()
    for spec in reg["cutoffs"]:
        file=HERE/spec["summary"]
        assert digest(file)==spec["sha"]
        point=read(file)
        branch=file.parent.parent
        prefix=hashlib.sha256()
        totals=Counter()
        presented=Counter()
        signal=set()
        with (branch/"groups.jsonl").open("rb") as stream:
            for idx in range(1,point["groups"]+1):
                line=stream.readline()
                prefix.update(line)
                g=json.loads(line)
                assert g["group"]==idx
                if g["task"] not in native:
                    continue
                presented[g["task"]]+=1
                mixed=0<g["wins"]<len(g["rides"])
                totals.update(groups=1,rides=len(g["rides"]),wins=g["wins"],commands=sum(r["steps"] for r in g["rides"]),
                              zero=int(not g["wins"]),mixed=int(mixed),varied=int(g["varying"]))
                if mixed:
                    signal.add(g["task"])
        assert g["commands"]==point["commands"]
        unions.update(presented)
        result[branch.name]=dict(native=dict(totals),distinct=len(presented),distinct_mixed=len(signal),
            all_groups=point["groups"],all_commands=point["commands"],budget=point["config"]["budget"],tape_prefix=prefix.hexdigest())
    course.register(OUT/"through-registered.json",dict(index=digest(index),branches=result,union_native=len(unions)))
    for name in sorted(result,key=lambda k:result[k]["distinct"],reverse=True)[:5]:
        r=result[name]
        print(name,r["distinct"],r["distinct_mixed"],r["native"],r["all_groups"],flush=True)
    print("branches",len(result),"native population",len(native),"union",len(unions),flush=True)


if __name__=="__main__":
    main()
