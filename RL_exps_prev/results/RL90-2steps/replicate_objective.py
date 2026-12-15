"""Replicate a prespecified physical-return finalist and verify each real trip in a scalar simulator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from audit_fuel_gradient import Board,Trip
from compare_probe import trial
from dev_receipt import main as freeze_dev
from pack_selection_runs import archive
from prepare_wave3 import HERE,DIP,ROOT,digest,encode,put
from seal_selected import seal
from transfer_selected import Actors,decide

PLAN=HERE/"credit-return-transfer-plan.json"
FAMILY="credit-return"
WAVE=90
REG=HERE/f"wave{WAVE}-candidates.json"
BANKS=f"transfer-banks-{WAVE}"


def register():
    plan=json.loads(PLAN.read_bytes());folder=HERE/"terminal-confirmation"/FAMILY
    choice=json.loads((folder/"selection.json").read_bytes());result=json.loads((folder/"decision.json").read_bytes())
    assert plan["family"]==FAMILY and plan["wave"]==WAVE
    assert result["qualified"] and result["selection"]==digest(folder/"selection.json")
    assert json.loads((folder/"independent-replay.json").read_bytes())["selection"]==result["selection"]
    assert plan["baseline"]==digest(DIP/"wave9/seal.json")
    files={p:digest(HERE/p) for p in ("replicate_objective.py","compare_probe.py","transfer_selected.py","seal_selected.py")}
    spec=dict(family=FAMILY,id=choice["winner"],parameters=choice["parameters"],parent=plan["baseline"],
              plan=digest(PLAN),qualification=digest(folder/"decision.json"),selection=result["selection"],source=choice["hashes"],
              entry=digest(HERE/"selected_policy_entry.py"),banks=digest(HERE/BANKS/"manifest.json"),
              separation=digest(HERE/BANKS/"concurrent-separation.json"),runner=files)
    put(REG,encode(spec))


def run(block):
    reg=json.loads(REG.read_bytes())
    for n,h in {**reg["source"],**reg["runner"]}.items():assert digest(HERE/n)==h,n
    assert reg["banks"]==digest(HERE/BANKS/"manifest.json") and reg["entry"]==digest(HERE/"selected_policy_entry.py")
    trial(block,Actors(reg),("first",FAMILY),BANKS,f"transfer-runs-{WAVE}",REG.name)


def audit():
    files=[];measures={}
    for label in ("dev","1","2","3","4"):
        path=ROOT/"results/E-0016/data/dev.jsonl" if label=="dev" else HERE/BANKS/f"block-{label}.jsonl"
        rows=list(map(json.loads,path.read_bytes().splitlines()));assert len(rows)==100
        checked=w9=candidate=gain=loss=0
        for row in rows:
            b=Board(row);p=HERE/f"transfer-runs-{WAVE}"/label/(row["name"]+".json");files.append(p)
            r=json.loads(p.read_bytes());assert r["geometry"]==row["geometry"] and r["registration"]==digest(REG)
            trips={};flags=[]
            for method in ("first",FAMILY):
                log=r["runs"][method];key=log["actions"]
                if key not in trips:
                    t=Trip(b)
                    for a in bytes.fromhex(key):t.step(a)
                    trips[key]=t;checked+=t.n
                t=trips[key];v=t.verdict()
                assert all(v[n]==log[n] for n in ("outcome","steps","refuels","repairs"))
                flags.append(t.status=="SUCCESS")
            a,z=flags;w9+=a;candidate+=z;gain+=z and not a;loss+=a and not z
        measures[label]=dict(first=w9,candidate=candidate,rescued=gain,lost=loss,actions=checked)
    archive(f"transfer-runs-{WAVE}",files)
    decide(WAVE,FAMILY);decision=json.loads((HERE/f"wave{WAVE}-decision.json").read_bytes())
    for k,v in decision["scores"].items():assert all(measures[k][n]==c for n,c in v.items())
    put(HERE/f"wave{WAVE}-transfer-audit.json",encode(dict(measures=measures,archive=digest(HERE/f"transfer-runs-{WAVE}.zip"),registration=digest(REG))))
    if decision["promoted"]:
        seal(FAMILY,PLAN.name);freeze_dev(WAVE)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("register","run","audit"));p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    if a.phase=="register":register()
    elif a.phase=="audit":audit()
    else:
        with ProcessPoolExecutor(a.workers) as pool:list(pool.map(run,("dev","1","2","3","4")))
        audit()
