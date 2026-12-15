"""Rebuild the registered initial tensors and recompute the paired pilot evidence."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

EV=Path(__file__).resolve().parent
BR=EV.parent
ROOT=BR.parents[1]
R=BR/"runs"
I02=ROOT/"results/E-0020/itinerary"
BANK=ROOT/"results/E-0020/train-t01/train.jsonl"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def lines(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]


def write(p,obj):
    with p.open("x",encoding="utf-8") as file:
        json.dump(obj,file,indent=2)
        file.write("\n")


def audit_pilots():
    assert sha(BANK)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    names=[r["name"] for r in lines(BANK)]
    rng=np.random.default_rng(58002)
    schedule=[[names[i] for i in rng.choice(len(names),size=12,replace=False)] for _ in range(5)]
    info={}
    for mode in ("strict","soft"):
        folder=R/("T02p-"+mode)
        log=lines(folder/"episodes.jsonl")
        updates=lines(folder/"updates.jsonl")
        assert len(log)==60 and len(updates)==5
        different=commands=wins=0
        for i,u in enumerate(updates):
            batch=log[i*12:(i+1)*12]
            assert [r["sampled"]["name"] for r in batch]==schedule[i]
            assert all(r["update"]==u["update"]==i+1 for r in batch)
            for r,adv in zip(batch,u["advantages"],strict=True):
                b,s=r["baseline"],r["sampled"]
                assert b["name"]==s["name"]
                for v in (b,s):
                    assert v["steps"]==len(v["moves"]) and v["success"]==(v["status"]=="SUCCESS")
                    assert v["reward"]==v["success"]-.001*min(v["steps"],150)
                diff=s["reward"]-b["reward"]
                assert diff==r["advantage"]==adv==0.
                different+=s["moves"]!=b["moves"]
                commands+=s["steps"]
                wins+=s["success"]
            assert u["gradient"]==u["weights"]==u["physical_probabilities"]==0 and u["device"]=="cuda:0"
        assert json.loads((folder/"closed.json").read_bytes())["mode"]==mode
        info[mode]=dict(pairs=len(log),sampled_commands=commands,success=wins,different_traces=different,
                        max_abs_advantage=0,updates=5,episodes_sha256=sha(folder/"episodes.jsonl"),
                        updates_sha256=sha(folder/"updates.jsonl"))
    return info


def main(engine):
    pilot=audit_pilots()
    initial=BR/"initial.pt"
    old=I02/"runs/I02/frozen.pt"
    assert sha(old)=="2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695"
    assert sha(I02/"policy_impl.py")==sha(BR/"itinerary_base.py")=="699f538527294dee81890fc216d015c5416c05f82b37a20a89cc079d35ad31bf"
    assert sha(BR/"finish58.py")=="72a3b465bd4672d542ed54e36ba816acd09768cac5e8ec7ed16785ce929557c0"
    sys.path[:0]=[str(I02),str(ROOT/"results/E-0018"),str(ROOT)]
    from policy_impl import Network
    torch.manual_seed(58002)
    Network()
    first=torch.nn.Linear(16,24)
    final=torch.nn.Linear(24,1)
    stored=torch.load(initial,weights_only=True,map_location="cpu")
    canonical=torch.load(old,weights_only=True,map_location="cpu")
    want={"base."+k:t for k,t in canonical.items()}
    want.update({"head.0.weight":first.weight,"head.0.bias":first.bias,"head.2.weight":torch.zeros_like(final.weight),
                 "head.2.bias":torch.zeros_like(final.bias),"variant":torch.tensor(0)})
    assert want.keys()==stored.keys() and all(want[k].dtype==stored[k].dtype and torch.equal(want[k],stored[k]) for k in want)
    archive=I02/"runs/I02/rl-08.jsonl"
    assert sha(archive)=="8f6606c9252f9d82ee74c006b8531cb40f633322f03805868428b218ba7459a9"
    drive=R/"T01/strict.jsonl"
    fields=("name","family","moves","status","steps","success","repairs","refuels")
    normalize=lambda p:{r["name"]:tuple(r[k] for k in fields) for r in lines(p)}
    original=normalize(archive)
    assert len(original)==100 and all(normalize(p)==original for p in (drive,R/"T00b/baseline.jsonl",R/"T01/plain.jsonl",R/"T01/soft.jsonl"))
    runtime=[BR/"finish58.py", BR/"itinerary_base.py",initial,ROOT/"results/E-0018/policy.py"]
    pins=dict(experiment=BR.name,run="T04a",module="finish58.py",weights="initial.pt",reference="runs/T01/strict.jsonl",
              reference_sha256=sha(drive),runtime={p.relative_to(ROOT).as_posix():sha(p) for p in runtime},
              runner_sha256=sha(engine),registered_base_sha256=sha(old),seed=58002,
              independently_rebuilt_tensors=len(want),pilots=pilot)
    write(EV/"T04a-pins.json",pins)
    print(sha(initial),len(want),pilot)


if __name__=="__main__":
    main(Path(sys.argv[1]))
