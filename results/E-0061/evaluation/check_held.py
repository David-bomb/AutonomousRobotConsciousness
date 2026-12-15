"""Recompute H03 paired address metrics and full dev contrasts without simulating a trip."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BR=HERE.parent
R=BR/"runs/H03"

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def dev(path):
    rows=[json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rows)==len({r["name"] for r in rows})==100 and all(r["steps"]==len(r["moves"]) for r in rows)
    return {r["name"]:r for r in rows}

def main():
    counter=read(R/"held.json")
    labels=read(R/"pair-maps.json")
    assert len(set(labels))==len(labels)==200
    with np.load(R/"pair-results.npz",allow_pickle=False) as data:
        meta=data["meta"];episodes=data["episode"];eligible=data["eligible"]
        closer=(meta[:,10]>meta[:,9])+.5*(meta[:,10]==meta[:,9])
        assert np.array_equal(closer,data["closer_goal"])
        ordinary=(meta[:,6]==0)&(meta[:,7]==0)&(meta[:,8]==0)
        metrics={}
        for key,mask in (("all",np.ones(len(meta),bool)),("nonterminal_ordinary",ordinary),("ordinary_with_alternative_action",ordinary&eligible)):
            assert counter[key]["pairs"]==int(mask.sum())
            means={}
            for name in ("closer_goal","A","B","A_original_eligible","A_other_action","B_other_action"):
                raw=data[name]
                use=mask & np.isfinite(raw)
                groups=[float(raw[use & (episodes==i)].mean()) for i in np.unique(episodes[use])]
                value=float(np.mean(groups))
                ref=counter[key]["map_scores"][name]
                assert ref["maps"]==len(groups) and ref["pairs"]==int(use.sum()) and abs(value-ref["mean"])<1e-10
                means[name]=value
            metrics[key]=dict(pairs=int(mask.sum()),means=means)
    initial=dev(BR/"runs/H00/initial.jsonl")
    A=dev(R/"A.jsonl")
    B=dev(R/"B.jsonl")
    def compare(left,right):
        assert left.keys()==right.keys()
        return dict(wins=sum(r["success"] for r in left.values()),gained=sum(r["success"]>right[k]["success"] for k,r in left.items()),
                    lost=sum(r["success"]<right[k]["success"] for k,r in left.items()),changed=sum(r["moves"]!=right[k]["moves"] for k,r in left.items()))
    out=dict(held=metrics,dev=dict(A_vs_B=compare(A,B),A_vs_initial=compare(A,initial),B_vs_initial=compare(B,initial)),
             source_sha256={k:sha(R/k) for k in ("pair-results.npz","held.json","A.jsonl","B.jsonl","pair-maps.json")})
    with (HERE/"held-audit.json").open("x",encoding="utf-8") as file:
        json.dump(out,file,indent=2)
        file.write("\n")
    print(json.dumps(out))

if __name__=="__main__":
    main()
