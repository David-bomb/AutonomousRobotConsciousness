"""Парные эффекты и причины остановки из опубликованных журналов, без симуляции."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def stage(path):
    data=rows(path)
    assert len(data)==len({r["name"] for r in data})==100
    assert all(r["success"]==int(r["status"]=="SUCCESS") and len(r["moves"])==r["steps"] for r in data)
    return {r["name"]:r for r in data}


def metrics(a,b):
    left,right=stage(a),stage(b)
    assert {k:v["family"] for k,v in left.items()}=={k:v["family"] for k,v in right.items()}
    gain=[k for k in left if right[k]["success"]>left[k]["success"]]
    loss=[k for k in left if right[k]["success"]<left[k]["success"]]
    fam=Counter({r["family"]:0 for r in left.values()})
    for k in left:
        fam[left[k]["family"]]+=right[k]["success"]-left[k]["success"]
    return {"start":sum(r["success"] for r in left.values()),"end":sum(r["success"] for r in right.values()),
            "gains":gain,"losses":loss,"previous_status_gains":dict(Counter(left[k]["status"] for k in gain)),
            "new_status_losses":dict(Counter(right[k]["status"] for k in loss)),
            "changed_sequences":sum(r["moves"]!=right[k]["moves"] for k,r in left.items()),"family_delta":fam,
            "previous_status":dict(Counter(r["status"] for r in left.values())),
            "end_status":dict(Counter(r["status"] for r in right.values())),
            "loss_no_first_service":{reason:sum(right[k]["status"]==reason and right[k].get(col)==0 for k in loss)
                                     for reason,col in (("EMPTY","refuels"),("BROKEN","repairs"))},
            "source_sha256":[hashlib.sha256(p.read_bytes()).hexdigest() for p in (a,b)]}


def audit():
    c,n,b,j,p=[EXP/branch/"runs" for branch in ("completion","inpaint","belief","vision","posterior")]
    final={k:HERE/k/"outcomes.jsonl" for k in ("C04","N04","B03","J03","E20-P04")}
    paths={"C00:C01":(c/"C00-dev.jsonl",c/"C01-dev.jsonl"),"C01:C02":(c/"C01-dev.jsonl",final["C04"]),
           "C03:C02":(c/"C03-dev.jsonl",final["C04"]),"N00:N02":(n/"N00/initial.jsonl",n/"N02/geometry.jsonl"),
           "N02:N03":(n/"N02/geometry.jsonl",final["N04"]),
           "B00c:B02":(b/"B00c/dev.jsonl",final["B03"]),
           "J00:J01s":(j/"J00/dev.jsonl",j/"J01s/epoch-08.jsonl"),
           "J01s:J02":(j/"J01s/epoch-08.jsonl",final["J03"]),
           "P00:P02":(p/"E20-P00/dev.jsonl",final["E20-P04"]),
           "P03:P02":(p/"E20-P03/dev.jsonl",final["E20-P04"])}
    for a,z in (("a","b"),("a","c"),("a","d"),("b","d"),("c","d")):
        paths[f"B00{a}:B00{z}"]=(b/f"B00{a}/dev.jsonl",b/f"B00{z}/dev.jsonl")
    return {name:metrics(*ends) for name,ends in paths.items()}


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
