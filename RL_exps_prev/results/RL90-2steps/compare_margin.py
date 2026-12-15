"""Run the independently frozen arrival-margin actor and wave9 on the new wave12 banks."""
import argparse
from importlib import import_module
import json
import os
import sys
from prepare_wave3 import HERE,DIP,ROOT,digest,encode,put

SOURCE={"first":DIP/"wave9/seal.json","margin":DIP/"margins/arrival-margin/seal.json"}
PLAN=HERE/"wave12-plan.json"
FRESH=HERE/"development-twelve"


def checked(mode):
    p=SOURCE[mode]
    expected="a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca" if mode=="first" else json.loads(PLAN.read_bytes())["seal"]
    assert digest(p)==expected
    spec=json.loads(p.read_bytes())
    for n,h in spec["files"].items():assert digest((p.parent/n).resolve())==h,n
    return spec


def run(mode,blocks):
    spec=checked(mode);p=SOURCE[mode]
    sys.path.insert(0,str(ROOT))
    for path in spec["pythonpath"]:sys.path.insert(0,str((p.parent/path).resolve()))
    import torch
    torch.set_num_threads(1)
    from maze.environment import Environment,Status
    from maze.levels import Level
    from maze.interface import Move
    moves=tuple(Move)
    runtime=import_module(spec["entry"])
    assert digest(type(p)(runtime.__file__))==spec["files"][spec["entry"]+".py"]
    weights=(p.parent/spec["weights"]).read_bytes()
    target=HERE/"margin-central"/mode
    target.mkdir(parents=True,exist_ok=True)
    for label in blocks:
        src=ROOT/"results/E-0016/data/dev.jsonl" if label=="dev" else FRESH/f"block-{label}.jsonl"
        if label!="dev":assert digest(src)==json.loads((FRESH/"manifest.json").read_bytes())["banks"][src.name]["sha256"]
        rows=list(map(json.loads,src.read_bytes().splitlines()))
        dest=target/(label+".jsonl")
        done=list(map(json.loads,dest.read_bytes().splitlines())) if dest.exists() else []
        assert all(r["seal"]==digest(p) for r in done)
        assert [r["geometry"] for r in done]==[r["geometry"] for r in rows[:len(done)]]
        with dest.open("a",encoding="utf8") as stream:
            for row in rows[len(done):]:
                level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
                env=Environment(level,health_period=2)
                controller=runtime.load(weights);trace=bytearray()
                while env.status==Status.RUNNING:
                    v=env.view
                    scores=controller.scores(v)
                    a=max(range(8),key=lambda i:scores[i])
                    assert len(scores)==8 and tuple(controller.previous)==(v.fuel_distance,v.repair_distance)
                    env.step(moves[a]);trace.append(a)
                record=dict(id=row["name"],geometry=row["geometry"],steps=env.steps,actions=trace.hex(),
                            outcome=env.status.name,refuels=env.refuels,repairs=env.repairs,seal=digest(p))
                stream.write(json.dumps(record,separators=(",",":"))+"\n");stream.flush()
        print(mode,label,flush=True)


def register():
    scores={}
    for label in ("dev","1","2","3","4"):
        batches=[]
        for family in ("first","margin"):
            data=list(map(json.loads,(HERE/"margin-central"/family/(label+".jsonl")).read_bytes().splitlines()))
            assert len(data)==len({r["geometry"] for r in data})==100
            assert all(r["seal"]==digest(SOURCE[family]) and len(bytes.fromhex(r["actions"]))==r["steps"] for r in data)
            batches.append(data)
        assert [r["geometry"] for r in batches[0]]==[r["geometry"] for r in batches[1]]
        paired=[(a["outcome"]=="SUCCESS",b["outcome"]=="SUCCESS") for a,b in zip(*batches)]
        scores[label]=dict(first=sum(a for a,b in paired),margin=sum(b for a,b in paired),
                           gained=sum(b and not a for a,b in paired),lost=sum(a and not b for a,b in paired))
    gains=[scores[k]["margin"]-scores[k]["first"] for k in ("1","2","3","4")]
    winner=scores["dev"]["margin"]>=87 and min(gains)>=-4 and sum(gains)>=4
    report=dict(plan=digest(PLAN),scores=scores,promoted=winner)
    put(HERE/"wave12-decision.json",encode(report))
    print(report,flush=True)
    if not winner:return
    folder=HERE/"wave12";folder.mkdir(exist_ok=True)
    spec=checked("margin");parent=SOURCE["margin"].parent
    def rebase(n):
        return os.path.relpath((parent/n).resolve(),DIP/"wave12").replace("\\","/")
    files={rebase(n):h for n,h in spec["files"].items()}
    extras={rebase(n):h for n,h in spec["extra_train"].items()}
    for n,row in json.loads((FRESH/"manifest.json").read_bytes())["banks"].items():
        extras["../development-twelve/"+n]=row["sha256"]
    put(folder/"selection.json",encode(dict(source=digest(SOURCE["margin"]),decision=digest(HERE/"wave12-decision.json"))))
    files["selection.json"]=digest(folder/"selection.json")
    put(folder/"seal.json",encode(dict(entry=spec["entry"],weights=rebase(spec["weights"]),pythonpath=[rebase(n) for n in spec["pythonpath"]],
                                      files=files,extra_train=extras)))
    print(digest(folder/"seal.json"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["margin","first","decide"])
    parser.add_argument("blocks",nargs="?",default="dev,1,2,3,4")
    args=parser.parse_args()
    if args.mode=="decide":register()
    else:run(args.mode,args.blocks.split(","))
