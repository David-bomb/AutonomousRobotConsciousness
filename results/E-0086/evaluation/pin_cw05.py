"""Check the author's frozen files, paired development selection and all primary training receipts before CW05-F."""
from hashlib import sha256
import json
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]
def main():
    run=BR/"runs"
    hand=run/"CW05-F/handoff.json"
    h=read(hand)
    assert h["experiment"]=="E-0086" and h["module"]=="actor86.py" and h["run"]=="F86-DEV"
    assert h["weights"]=="runs/CW04/frozen.pt" and h["reference"]=="runs/CW04/both-rl.jsonl"
    assert all(sha(ROOT/k)==want for k,want in h["runtime"].items())
    assert all(sha(BR/k)==want for k,want in h["all_runs"].items())
    assert all(sha(ROOT/k)==want for k,want in h["physics"].items())
    assert set(h["runtime"])=={f"results/E-0086/{s}" for s in ("actor86.py","world86.py","cert86.py",h["weights"])}|{"results/E-0078/route_base.py","results/E-0018/policy.py"}
    assert sha(HERE/"replay_pinned.py")==h["runner_sha256"] and sha(BR/h["reference"])==h["reference_sha256"]
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert sha(dev)==h["dev_sha256"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    summary=read(run/"CW04/result.json")
    wsha=sha(BR/h["weights"])
    assert wsha==summary["frozen_sha256"]==sha(run/"CW03/both.pt")
    frozen=torch.load(BR/h["weights"],weights_only=True,map_location="cpu")
    assert frozen["mode"]=="both" and frozen["budget"]==2
    expected=[s["name"] for s in rows(dev)]
    all_rows={}
    for mode in ("none","both"):
        for stage in ("start","rl"):
            tag=f"{mode}-{stage}"
            table=rows(run/"CW04"/(tag+".jsonl"))
            assert [r["name"] for r in table]==expected and len(expected)==100
            assert all(len(r["moves"])==r["steps"] and r["success"]==(r["status"]=="SUCCESS") for r in table)
            assert sum(r["success"] for r in table)==summary[tag]["success"]
            all_rows[tag]=table
    paired={}
    for a,b in (("both-start","both-rl"),("none-start","none-rl"),("none-start","both-start"),("none-rl","both-rl")):
        x,y=all_rows[a],all_rows[b]
        paired[a+" -> "+b]=dict(gain=sum(u["success"]<v["success"] for u,v in zip(x,y)),loss=sum(u["success"]>v["success"] for u,v in zip(x,y)),
                               changed=sum(u["moves"]!=v["moves"] for u,v in zip(x,y)))
    sealed=dict(h,weights_sha256=wsha,handoff_sha256=sha(hand),scores={k:sum(r["success"] for r in rs) for k,rs in all_rows.items()},paired=paired)
    with (HERE/"F86-DEV-pins.json").open("x",encoding="utf-8") as file:json.dump(sealed,file,indent=2)
    print(json.dumps({k:sealed[k] for k in ("scores","paired","weights_sha256","handoff_sha256")}))
if __name__=="__main__":
    main()
