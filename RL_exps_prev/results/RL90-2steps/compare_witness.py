"""Check the primary frozen station candidate and independently compare it to standard wave9."""
import argparse
import json
import os
import sys
from compare_probe import trial
from prepare_wave3 import HERE,DIP,ROOT,digest,encode,put
from transfer_selected import decide

PLAN=HERE/"witness-transfer-plan.json"
SPEC=json.loads(PLAN.read_bytes())
WORKER=DIP/SPEC["worker"]
BANKS="transfer-banks-32"
RUNS="transfer-runs-32"
REG="wave32-candidates.json"


def register():
    seal=WORKER/"seal.json"
    assert digest(seal)==SPEC["seal"] and digest(DIP/"wave9/seal.json")==SPEC["parent"]
    spec=json.loads(seal.read_bytes())
    for name,h in spec["files"].items():assert digest((WORKER/name).resolve())==h,name
    location=HERE.parent/"diplom-rl90-witness/specific-stations"
    if not location.exists():location=WORKER
    blocks=[]
    for split in ("hold-1","hold-2"):
        logs=[json.loads(p.read_bytes()) for p in (location/split).glob("*.json")]
        assert len(logs)==len({r["geometry"] for r in logs})==100
        pairs=[tuple(r["arms"][k]["outcome"]=="SUCCESS" for k in ("wave9","specific")) for r in logs]
        blocks.append(dict(parent=sum(a for a,b in pairs),specific=sum(b for a,b in pairs),
                           rescued=sum(b and not a for a,b in pairs),lost=sum(a and not b for a,b in pairs)))
    gains=[s["specific"]-s["parent"] for s in blocks]
    eligible=min(gains)>=0 and sum(gains)>0
    data=dict(eligible=eligible,worker_holds=blocks,seal=digest(seal),plan=digest(PLAN),
              compare=digest(HERE/"compare_witness.py"),routine=digest(HERE/"compare_probe.py"))
    if eligible:
        from generate_development import main
        main(32)
        data["banks"]=digest(HERE/BANKS/"manifest.json")
    put(HERE/REG,encode(data))
    print(data,flush=True)


class Actors:
    def __init__(self):
        sys.path.insert(0,str(WORKER))
        import station_policy
        self.policy=station_policy
        self.model=station_policy.load((WORKER/"frozen.pt").read_bytes())

    def scores(self,v,pair,mode):
        pol=self.policy
        if mode=="first" or not pol.margin.previous.active(v):return pol.reference(v,pair)
        return pol.adjust(v,pair,pol.predict(self.model.net,v,pair),self.model.cfg)


def seal():
    choice=json.loads((HERE/"wave32-decision.json").read_bytes())["promoted"]
    if not choice:return
    target=HERE/"wave32";target.mkdir(exist_ok=True)
    src=json.loads((WORKER/"seal.json").read_bytes())
    def rebase(path):return os.path.relpath((WORKER/path).resolve(),DIP/"wave32").replace(os.sep,"/")
    files={rebase(n):h for n,h in src["files"].items()}
    extra={rebase(n):h for n,h in src["extra_train"].items()}
    for n,r in json.loads((HERE/BANKS/"manifest.json").read_bytes())["banks"].items():
        extra["../"+BANKS+"/"+n]=r["sha256"]
    put(target/"selection.json",encode(dict(choice=choice,source=SPEC["seal"],decision=digest(HERE/"wave32-decision.json"))))
    files["selection.json"]=digest(target/"selection.json")
    put(target/"seal.json",encode(dict(entry=src["entry"],weights=rebase(src["weights"]),
        pythonpath=[rebase(n) for n in src["pythonpath"]],files=files,extra_train=extra)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase");a=p.parse_args()
    if a.phase=="register":register()
    else:
        reg=json.loads((HERE/REG).read_bytes())
        assert reg["eligible"] and reg["compare"]==digest(HERE/"compare_witness.py")
        assert reg["seal"]==digest(WORKER/"seal.json") and reg["banks"]==digest(HERE/BANKS/"manifest.json")
        if a.phase=="decide":
            decide(32,"specific");seal()
        else:
            actor=Actors()
            for split in a.phase.split(","):trial(split,actor,("first","specific"),BANKS,RUNS,REG)
