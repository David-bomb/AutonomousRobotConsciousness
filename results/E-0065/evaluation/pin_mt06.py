"""Verify the frozen MT05S source and paired comparison files."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
RUN=BR/"runs"
DEV_SHA="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    r=[json.loads(line) for line in p.read_bytes().splitlines()]
    result={x["name"]:x for x in r}
    assert len(result)==len(r)==100
    assert all(x["steps"]==len(x["moves"]) and x["success"]==(x["status"]=="SUCCESS") for x in r)
    return result

def main():
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert sha(dev)==DEV_SHA
    names={json.loads(line)["name"] for line in dev.read_bytes().splitlines()}
    f=read(BR/"freeze.json")
    assert (f["phase"],f["mode"],f["dev"])==("MT05S","S",DEV_SHA)
    lock=read(BR/"actor-lock.json")
    assert sha(BR/"actor-lock.json")==f["code_lock"] and all(sha(BR/k)==v for k,v in lock.items())
    source=RUN/"MT04T/model.pt"
    reference=RUN/"MT05S/episodes.jsonl"
    assert BR/f["weights"]==source and BR/f["reference"]==reference
    assert sha(source)==read(RUN/"MT04T/summary.json")["weights"]==f["weights_sha256"]
    assert sha(reference)==f["reference_sha256"]
    g05=BR.parent/"E-0021/conditional/runs/G05-u12-dev.jsonl"
    assert sha(g05)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
    archive=BR.parent/"E-0038/evaluation/W04/outcomes.jsonl"
    tabs={"G05":rows(g05),"W04":rows(archive)}
    for phase,mode in [("MT03U","U"),("MT03L","L"),("MT03S","S"),("MT05S","S"),("MT05U","US"),("MT05X","L")]:
        folder=RUN/phase
        r=rows(folder/"episodes.jsonl")
        summary=read(folder/"summary.json")
        expected_weight=sha(RUN/("MT02T/model.pt" if phase.startswith("MT03") else "MT04T/model.pt"))
        assert expected_weight==summary["weight"] and summary["mode"]==mode
        assert sha(folder/"episodes.jsonl")==summary["episodes"] and summary["success"]==sum(x["success"] for x in r.values())
        assert all(sum(x["geometry"].values())==x["steps"] and x["accepted"]==x["geometry"].get("fixed",0)+x["geometry"].get("exit",0) for x in r.values())
        tabs[phase]=r
    assert all(set(tab)==names for tab in tabs.values())
    pairs={}
    for left,right in [("MT03U","MT03L"),("MT03L","MT03S"),("MT03S","MT05S"),("MT05U","MT05S"),("MT05X","MT05S"),("G05","MT05S"),("W04","MT05S")]:
        a,b=tabs[left],tabs[right]
        pairs[left+"->"+right]=dict(gains=sum(b[k]["success"]>a[k]["success"] for k in names),
            losses=sum(b[k]["success"]<a[k]["success"] for k in names),changed=sum(b[k]["moves"]!=a[k]["moves"] for k in names))
    scores={tag:sum(x["success"] for x in rr.values()) for tag,rr in tabs.items()}
    assert scores["MT05S"]==f["success"]
    runtime=[(BR/k).resolve() for k in ("tree.py","policy_impl.py","../E-0038/exits.py","../E-0018/policy.py",
        "../E-0021/conditional/guarded/route_base.py","../E-0021/conditional/guarded/direction_base.py","../E-0021/conditional/guarded/policy_impl.py")]
    pins=dict(experiment=BR.name,run="MT06",module="policy_impl.py",weights=f["weights"],
              reference=f["reference"],reference_sha256=f["reference_sha256"],runtime={p.relative_to(ROOT).as_posix():sha(p) for p in [*runtime,source]},
              selection=dict(rule="MT05S fixed before measurement",scores=scores,paired=pairs,freeze_sha256=sha(BR/"freeze.json"),
                             code_lock_sha256=f["code_lock"],E38_reference_sha256=sha(archive)),
              runner_sha256=sha(HERE/"replay_pinned.py"))
    with (HERE/"MT06-pins.json").open("x",encoding="utf-8") as file:
        json.dump(pins,file,indent=2)
        file.write("\n")
    print(json.dumps(pins["selection"]))

if __name__=="__main__":
    main()
