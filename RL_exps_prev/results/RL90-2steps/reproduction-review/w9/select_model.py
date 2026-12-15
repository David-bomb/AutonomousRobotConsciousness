"""Apply the registered W9 selection rule to new outputs only, then seal the selected model."""
import json
import os
from pathlib import Path

from backup import DIP, RL
from context import RUN as HERE
from measure import banks, sources, FRESH
from stage import ROOT, LOCAL, sha, write


def read(path):
    return json.loads(path.read_bytes())


def main():
    data = banks()
    inputs=sources()
    parent_ref=HERE/"parent-registration.json"
    counted = {}
    tapes = {}
    for family in ("wave4","first","combined"):
        tapes[family] = {}
        for label,maps in data.items():
            rows = [json.loads(line) for line in (FRESH/family/(label+".jsonl")).read_bytes().splitlines()]
            if [(r["id"],r["geometry"]) for r in rows] != [(r["name"],r["geometry"]) for r in maps]:
                raise ValueError((family,label))
            if parent_ref.is_file():
                if sha(FRESH/family/(label+".jsonl"))!=read(FRESH/family/"journal-sha256.json")[label]:
                    raise ValueError(f"Journal changed after its physical run: {family}/{label}")
                seal=(read(parent_ref)["sha256"] if family=="wave4" else sha(LOCAL/"wave9"/f"candidate-{family}.json"))
                if any((r["candidate"],r["registration"],r["bank"],r["bank_sha256"]) !=
                       (family,seal,label,inputs[label][1]) for r in rows):
                    raise ValueError(f"Wrong candidate or bank binding for {family}/{label}")
            tapes[family][label] = [r["outcome"]=="SUCCESS" for r in rows]
    reg = read(RL/"wave9-candidates.json")
    hash_map = read(HERE/"stage-hashes.json")["dependency_hashes"]
    folder = LOCAL/"wave9"
    # Derive the registration from the physical inputs and the new weights.
    plan_path = HERE/"wave9-plan.json" if (HERE/"wave9-plan.json").is_file() else RL/"wave9-plan.json"
    rebuilt = {**reg,"plan":sha(plan_path),"dependency_hashes":{}}
    for rel,h in hash_map.items():
        path = (folder/rel).resolve()
        if path!=folder/"first_combined.py":
            rebuilt["dependency_hashes"][path.relative_to(ROOT).as_posix()] = h
    write(FRESH/"wave9-candidates.json",rebuilt)
    for family in ("first","combined"):
        scores={}
        for label,won in tapes[family].items():
            if label=="dev":
                scores["dev"]=sum(won)
                continue
            base=tapes["wave4"][label]
            delta=[int(b)-int(a) for a,b in zip(base,won)]
            scores[label]=dict(candidate=sum(won),baseline=sum(base),rescued=delta.count(1),lost=delta.count(-1),change=sum(delta))
        diff=[scores[str(i)]["change"] for i in range(1,5)]
        counted[family]=dict(plan=sha(plan_path), scores=scores,
                            promoted=scores["dev"]>=87 and min(diff)>=-4 and sum(diff)>=4)
        write(FRESH/family/"decision.json",counted[family])
    def rank(f):
        s=counted[f]["scores"]
        fresh=[s[str(i)]["candidate"] for i in range(1,5)]
        return min(fresh),sum(fresh),s["dev"],f=="first"
    winner=max((f for f in counted if counted[f]["promoted"]),key=rank,default=None)
    write(FRESH/"wave9-decision.json",dict(candidates=counted,promoted=winner,registration=sha(FRESH/"wave9-candidates.json")))
    parent = LOCAL/"wave4/seal.json"
    extras=dict(read(parent)["extra_train"])
    for name,r in read(RL/"development-seven/manifest.json")["banks"].items():
        extras["../development-seven/"+name]=r["sha256"]
    def seal(family,choice_name,seal_name):
        write(folder/choice_name,dict(family=family,decision=sha(FRESH/"wave9-decision.json")))
        hashes={**hash_map,choice_name:sha(folder/choice_name)}
        write(folder/seal_name,dict(entry="first_combined",weights=choice_name,pythonpath=["."],
                                   files=hashes,extra_train=extras))
    if winner is not None:
        seal(winner,"selection.json","seal.json")
        print("winner",winner,"seal",sha(folder/"seal.json"),flush=True)
    else:
        print("Neither candidate qualified",flush=True)
    if winner!="first" and (HERE/"parent-registration.json").is_file():
        seal("first","named-first-selection.json","named-first-seal.json")


if __name__=="__main__":
    main()
