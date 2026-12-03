"""Run frozen candidates and wave 4 on paired fresh-development starts, once per map."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"survey"));sys.path.insert(0,str(HERE/"fuelreturn"))
from runtime import env_for,MOVES,Status
from fuel_policy import load


def scorer(family,i):
    if family=="wave4":
        ctrl=load()
        return lambda v,pair:ctrl.scores(v,pair)
    module=__import__({"opening":"opening_model","switch":"physical_switch","paired":"counterfactual_actor",
                       "grammar":"grammar_policy","advantage":"advantage_update","field":"field_policy"}[family])
    option=module.options()[i]
    return lambda v,pair:module.scores(v,pair,option)[0]


def main():
    ap=argparse.ArgumentParser();ap.add_argument("family",choices=["wave4","opening","switch","paired","grammar","advantage","field"])
    ap.add_argument("--id",type=int,default=0);ap.add_argument("--blocks",default="1,2,3,4")
    ap.add_argument("--wave",type=int,choices=(6,7),default=6)
    args=ap.parse_args()
    if args.family!="wave4":
        selected=json.loads((HERE/f"wave{args.wave}-candidates.json").read_bytes())
        assert [args.family,args.id] in selected["candidates"]
        for key,h in selected["files"].items():assert sha256((HERE/key).read_bytes()).hexdigest()==h,key
    else:
        assert sha256((HERE/"wave4/seal.json").read_bytes()).hexdigest()=="51b7192831575f572dcd726abd1e896213bf10cf9d2e13425c77dcf3c1bf3fb3"
    choose=scorer(args.family,args.id);banks=HERE/("development-new" if args.wave==6 else "development-seven")
    bankmanifest=json.loads((banks/"manifest.json").read_bytes())["banks"]
    out=HERE/("fresh-runs" if args.wave==6 else "fresh-seven-runs")/f"{args.family}-{args.id}"
    out.mkdir(parents=True,exist_ok=True)
    for block in map(int,args.blocks.split(",")):
        source=banks/f"block-{block}.jsonl";data=source.read_bytes()
        assert sha256(data).hexdigest()==bankmanifest[source.name]["sha256"]
        rows=[json.loads(x) for x in data.splitlines()]
        dest=out/source.name;done=[json.loads(x) for x in dest.read_bytes().splitlines()] if dest.exists() else []
        keys={r["geometry"] for r in done}
        assert len(keys)==len(done) and keys<={r["geometry"] for r in rows}
        with dest.open("a",encoding="utf8") as f:
            for r in rows:
                if r["geometry"] in keys:continue
                env=env_for(r);pair=(None,None);actions=bytearray()
                while env.status==Status.RUNNING:
                    v=env.view;a=int(choose(v,pair).argmax());actions.append(a)
                    pair=v.fuel_distance,v.repair_distance;env.step(MOVES[a])
                row=dict(id=r["name"],geometry=r["geometry"],tier=r["tier"],outcome=env.status.name,steps=env.steps,
                         fuel_stops=env.refuels,repairs=env.repairs,actions=actions.hex())
                done.append(row);f.write(json.dumps(row,separators=(",",":"))+"\n");f.flush()
        print(args.family,args.id,block,len(done),sum(r["outcome"]=="SUCCESS" for r in done),flush=True)


if __name__=="__main__":main()
