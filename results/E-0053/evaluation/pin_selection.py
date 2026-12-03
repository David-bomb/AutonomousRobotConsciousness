"""Rebuild rank and freeze runtime for the prospective P05."""
from hashlib import sha256
import json
from pathlib import Path
import sys

EV=Path(__file__).resolve().parent
BR=EV.parent
ROOT=BR.parents[1]
R=BR/"runs"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    data=[json.loads(s) for s in path.read_bytes().splitlines()]
    assert len({r["name"] for r in data})==len(data)==100
    assert all(r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS") for r in data)
    return {r["name"]:r for r in data}


def main(runner):
    n=read(BR/"budget.json")["N"]
    initial=read(R/"P00/manifest.json")["sources"]
    assert initial==read(R/"P04/manifest.json")["sources"]
    data={}
    keys=[]
    weights={}
    g05=ROOT/"results/E-0021/conditional/runs/G05-u12-dev.jsonl"
    assert sha(g05)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
    orig=rows(g05)
    for arm in "AB":
        assert read(R/("P03"+arm)/"result.json")["N"]==n
        for update in (n//2,n):
            tag=f"{arm}-{update}"
            e=rows(R/"P04"/(tag+".jsonl"))
            assert e.keys()==orig.keys()
            score=sum(r["success"] for r in e.values())
            steps=sum(r["steps"] for r in e.values() if r["success"])
            w=R/("P03"+arm)/f"u-{update:05d}.pt"
            s=read(R/"P04"/(tag+"-score.json"))
            assert (s["score"],s["success_steps"],s["weight"])==(score,steps,sha(w))
            keys.append((-score,steps,update,arm))
            data[tag]=e
            weights[tag]=w
    *_,upd,arm=min(keys)
    tag=f"{arm}-{upd}"
    selected=R/"P04/selected.pt"
    freeze=read(R/"P04/selection.json")
    assert freeze["chosen"]["tag"]==tag and freeze["weight"]==sha(selected)==sha(weights[tag])
    runtime={}
    sources=[BR/"physical_policy.py",ROOT/"results/E-0018/policy.py",
             *[ROOT/"results/E-0047"/f for f in ("policy_impl.py","guard_base.py","direction_base.py","route_base.py")]]
    for code in sources:
        assert sha(code)==initial[str(code.relative_to(ROOT))]
        runtime[code.relative_to(ROOT).as_posix()]=sha(code)
    guard=ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt"
    assert sha(guard)=="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"
    for path in (selected,guard):
        runtime[path.relative_to(ROOT).as_posix()]=sha(path)
    ref=R/"P04"/(tag+".jsonl")
    compare=lambda left,right:dict(gains=sum(left[k]["success"]>right[k]["success"] for k in left),
                                   losses=sum(left[k]["success"]<right[k]["success"] for k in left))
    pins=dict(experiment=BR.name,run="P05",module="physical_policy.py",weights=selected.relative_to(BR).as_posix(),
              reference=ref.relative_to(BR).as_posix(),reference_sha256=sha(ref),runtime=runtime,
              selected=tag,ranking=sorted(keys),selection_sha256=sha(R/"P04/selection.json"),runner_sha256=sha(runner),
              final_A_vs_B=compare(data[f"A-{n}"],data[f"B-{n}"]),final_A_vs_G05=compare(data[f"A-{n}"],orig))
    with (EV/"P05-pins.json").open("x",encoding="utf-8") as file:
        json.dump(pins,file,indent=2)
        file.write("\n")
    print(tag,pins["final_A_vs_B"],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
