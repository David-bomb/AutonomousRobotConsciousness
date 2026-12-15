"""Prospective replication of the locked nearest-service ablation on fresh physical starts."""
import argparse
import json
import os
import sys
from compare_probe import trial
from prepare_wave3 import HERE,DIP,digest,encode,put
from transfer_selected import decide

PLAN=HERE/"nearest-replication-plan.json"
SPEC=json.loads(PLAN.read_bytes())
SRC=DIP/"witness/specific-stations"
LOCAL=HERE.parent/"diplom-rl90-witness/specific-stations"
if not LOCAL.is_dir():LOCAL=SRC
REG=HERE/"wave36-candidates.json"
BANKS="transfer-banks-36"
RUNS="transfer-runs-36"


def register():
    assert digest(SRC/"seal.json")==SPEC["runtime_seal"] and digest(LOCAL/"freeze.json")==SPEC["freeze"]
    old=json.loads((SRC/"seal.json").read_bytes())
    for n,h in old["files"].items():assert digest((SRC/n).resolve())==h
    payload=json.loads((LOCAL/"freeze.json").read_bytes())["physical_arms"]["nearest"]
    assert payload["sha256"]==SPEC["weights"]==digest(LOCAL/payload["file"])
    assert payload["config"]==SPEC["configuration"]
    rows={}
    for split in ("hold-1","hold-2"):
        maps=[json.loads(p.read_bytes()) for p in (LOCAL/split).glob("*.json")]
        assert len(maps)==len({r["geometry"] for r in maps})==100
        rows[split]=[sum(r["arms"][k]["outcome"]=="SUCCESS" for r in maps) for k in ("wave9","nearest")]
    assert rows=={"hold-1":[78,80],"hold-2":[88,89]}
    from generate_development import main
    main(36)
    put(REG,encode(dict(parent=SPEC["parent"],weights=SPEC["weights"],frozen=SPEC["freeze"],
        plan=digest(PLAN),held_used_for_selection=rows,maps=digest(HERE/BANKS/"manifest.json"),
        routine=digest(HERE/"replicate_nearest.py"),trial=digest(HERE/"compare_probe.py"))))


class Actors:
    def __init__(self):
        sys.path.insert(0,str(SRC))
        import station_policy
        self.policy=station_policy
        self.net=station_policy.load((LOCAL/"nearest-frozen.pt").read_bytes())
        assert self.net.cfg==SPEC["configuration"]

    def scores(self,v,pair,mode):
        p=self.policy
        if mode=="first" or not p.margin.previous.active(v):return p.reference(v,pair)
        return p.adjust(v,pair,p.predict(self.net.net,v,pair),self.net.cfg)


def seal():
    decision=HERE/"wave36-decision.json"
    if json.loads(decision.read_bytes())["promoted"]!="nearest":return
    folder=HERE/"wave36";folder.mkdir(exist_ok=True)
    manifest=json.loads((SRC/"seal.json").read_bytes())
    def rebase(n):return os.path.relpath((SRC/n).resolve(),DIP/"wave36").replace(os.sep,"/")
    files={rebase(n):h for n,h in manifest["files"].items() if n!="frozen.pt"}
    banks={rebase(n):h for n,h in manifest["extra_train"].items()}
    put(folder/"nearest-frozen.pt",(LOCAL/"nearest-frozen.pt").read_bytes())
    files["nearest-frozen.pt"]=digest(folder/"nearest-frozen.pt")
    assert files["nearest-frozen.pt"]==SPEC["weights"]
    for n in ("pick-maps.jsonl","hold-1-maps.jsonl","hold-2-maps.jsonl"):
        put(folder/n,(LOCAL/n).read_bytes());banks[n]=digest(folder/n)
    for n,row in json.loads((HERE/BANKS/"manifest.json").read_bytes())["banks"].items():
        banks["../"+BANKS+"/"+n]=row["sha256"]
    put(folder/"selection.json",encode(dict(choice="nearest",source=SPEC["freeze"],decision=digest(decision))))
    files["selection.json"]=digest(folder/"selection.json")
    put(folder/"seal.json",encode(dict(entry=manifest["entry"],weights="nearest-frozen.pt",
        pythonpath=[rebase(n) for n in manifest["pythonpath"]],files=files,extra_train=banks)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase");a=p.parse_args()
    if a.phase=="register":register()
    else:
        r=json.loads(REG.read_bytes())
        assert r["routine"]==digest(HERE/"replicate_nearest.py") and r["weights"]==digest(LOCAL/"nearest-frozen.pt")
        assert r["maps"]==digest(HERE/BANKS/"manifest.json") and r["plan"]==digest(PLAN)
        if a.phase=="decide":
            decide(36,"nearest");seal()
        else:
            ctrl=Actors()
            for block in a.phase.split(","):trial(block,ctrl,("first","nearest"),BANKS,RUNS,REG.name)
