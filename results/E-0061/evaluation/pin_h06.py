"""Recompute the H05 decision from the three eligible physical dev logs."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
RUN=BR/"runs"

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def rank(tag,folder,weight,count,names):
    ref=folder/(tag+".jsonl")
    rows=[json.loads(line) for line in ref.read_bytes().splitlines()]
    assert len(rows)==len(names)==100 and {r["name"] for r in rows}==names
    assert all(r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS") for r in rows)
    wins=[r for r in rows if r["success"]]
    score=read(folder/(tag+"-score.json"))
    assert score["score"]==len(wins) and sum(r["steps"] for r in wins)==score["success_steps"] and score["weight"]==sha(weight)
    return (-len(wins),score["success_steps"],count),weight,ref

def main():
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert sha(dev)=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    names={json.loads(line)["name"] for line in dev.read_bytes().splitlines()}
    n=read(BR/"budget.json")["N"]
    ranks=[rank("A",RUN/"H03",RUN/"H02t/A-2400.pt",0,names)]
    ranks.extend(rank("rl-"+str(k),RUN/"H05",RUN/"H04t"/f"u-{k:05d}.pt",k,names) for k in (n//2,n))
    (neg,steps,count),weight,reference=min(ranks)
    selected=read(RUN/"H05/selection.json")
    frozen=RUN/"H05/selected.pt"
    assert (count,-neg)==(selected["count"],selected["score"])
    assert weight==BR/selected["source"] and reference==BR/selected["reference"]
    assert sha(weight)==sha(frozen)==selected["weights"] and sha(reference)==selected["trace_hash"]
    actor=BR/"actor61.py"
    view=ROOT/"results/E-0018/policy.py"
    assert sha(view)=="7ba3f58990515b438311ffe8f4e29a269bb67523e71633712cd5ffa7adedaa2e"
    assert sha(actor)==read(BR/"pretraining-code-lock.json")["actor61.py"]==read(RUN/"H05/inputs.json")["sources"]["results/E-0061/actor61.py"]
    pins=dict(experiment=BR.name,run="H06",module=actor.name,weights=frozen.relative_to(BR).as_posix(),
              reference=reference.relative_to(BR).as_posix(),reference_sha256=sha(reference),
              runtime={p.relative_to(ROOT).as_posix():sha(p) for p in (actor,view,frozen)},
              selection=dict(winner=selected,ranking=[v[0] for v in ranks],selected_successful_steps=steps,
                             code_lock_sha256=sha(BR/"pretraining-code-lock.json"),author_selection_sha256=sha(RUN/"H05/selection.json")),
              runner_sha256=sha(HERE/"replay_pinned.py"))
    with (HERE/"H06-pins.json").open("x",encoding="utf-8") as file:
        json.dump(pins,file,indent=2)
        file.write("\n")
    print(pins["selection"])

if __name__=="__main__":
    main()
