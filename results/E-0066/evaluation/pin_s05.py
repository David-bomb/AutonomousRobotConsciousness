"""Recompute the registered S05 selection among D4 before RL, halfway and final."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
RUN=BR/"runs"

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def main():
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert sha(dev)=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    names={json.loads(line)["name"] for line in dev.read_bytes().splitlines()}
    n=read(BR/"budget.json")["N"]
    choices=[]
    controls={}
    for count in (0,n//2,n):
        for arm in "FG":
            weight=(RUN/"S00"/("initial-D4.pt" if arm=="G" else "initial-F.pt")) if count==0 else RUN/f"S03t-{arm}"/f"u-{count:05d}.pt"
            reference=(RUN/("S02/I-D4-h0.jsonl" if arm=="G" else "S01/I-g0.jsonl")) if count==0 else RUN/"S04"/f"{arm}-{count}.jsonl"
            r=[json.loads(line) for line in reference.read_bytes().splitlines()]
            assert len(r)==len(names)==100 and {x["name"] for x in r}==names
            assert all(x["steps"]==len(x["moves"]) and x["success"]==(x["status"]=="SUCCESS") for x in r)
            score=sum(x["success"] for x in r)
            steps=sum(x["steps"] for x in r if x["success"])
            controls[f"{arm}-{count}"]=dict(score=score,success_steps=steps,trace_sha256=sha(reference),weight_sha256=sha(weight))
            if arm=="G":
                choices.append(((-score,steps,count),weight,reference))
    (negative,steps,count),w,reference=min(choices)
    sel=read(RUN/"S04/selection.json")
    frozen=RUN/"S04/selected.pt"
    assert (count,-negative)==(sel["count"],sel["score"]) and BR/sel["source"]==w
    assert sha(w)==sha(frozen)==sel["weights"] and sha(reference)==sel["trace_sha"] and BR/sel["reference"]==reference
    paths=["results/E-0066/actor66.py","results/E-0018/policy.py","results/E-0058/itinerary_base.py",
           *["results/E-0047/"+s for s in ("guard_base.py","direction_base.py","route_base.py")]]
    runtime={s:sha(ROOT/s) for s in paths}
    for phase in ("S00","S01","S02","S03p-F","S03p-G","S03t-F","S03t-G","S04"):
        recorded=read(RUN/phase/"inputs.json")["code"]
        assert all(recorded[k]==h for k,h in runtime.items())
    runtime[frozen.relative_to(ROOT).as_posix()]=sha(frozen)
    pins=dict(experiment=BR.name,run="S05",module="actor66.py",weights=frozen.relative_to(BR).as_posix(),
              reference=sel["reference"],reference_sha256=sha(reference),runtime=runtime,
              selection=dict(winner=sel,ranking=[k for k,_,_ in choices],arms=controls,successful_steps=steps,
                             author_selection_sha256=sha(RUN/"S04/selection.json")),runner_sha256=sha(HERE/"replay_pinned.py"))
    with (HERE/"S05-pins.json").open("x",encoding="utf-8") as file:
        json.dump(pins,file,indent=2)
        file.write("\n")
    print(json.dumps(pins["selection"]))

if __name__=="__main__":
    main()
