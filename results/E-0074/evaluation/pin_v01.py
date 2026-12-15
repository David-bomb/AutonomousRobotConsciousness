"""Independently verify the author archive, rank and paired controls before one E18-dev run."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]

def main():
    source=BR/"handoff.json"
    h=read(source)
    zipfile=BR/"V01-source.zip"
    assert sha(zipfile)==h["snapshot_sha256"]
    assert sha(HERE/"replay_pinned.py")==h["runner_sha256"]
    with ZipFile(zipfile) as z:
        for name in z.namelist():
            assert not name.startswith("/") and ".." not in name.split("/")
            assert z.read(name)==(ROOT/name).read_bytes()
        assert set(h["runtime"])<=set(z.namelist())
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert sha(dev)==h["dev_sha256"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    names={r["name"] for r in rows(dev)}
    allrows={}
    scores={}
    for p in sorted(BR.glob("D0*-score.json")):
        tag=p.name.removesuffix("-score.json")
        raw=rows(BR/(tag+".jsonl"))
        summary=read(p)
        assert len(raw)==100 and {r["name"] for r in raw}==names
        assert all(r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS") for r in raw)
        assert sum(r["success"] for r in raw)==summary["success"]
        scores[tag]=summary["success"]
        allrows[tag]={r["name"]:r for r in raw}
    mode=max(("H","P"),key=lambda k:scores["D01-"+k+"-cycle"])
    assert mode==h["mode"] and scores[f"D01-{mode}-cycle"]==h["score"]
    assert h["reference"]==f"D01-{mode}-cycle.jsonl" and h["weights"]=="R01-cycle-u08.pt"
    assert h["module"]=="frozen_actor.py" and sha(BR/h["reference"])==h["reference_sha256"]
    assert all(sha(ROOT/k)==v for k,v in h["runtime"].items())
    assert sha(BR/h["weights"])==read(HERE/"learning-audit.json")["R01"]["cycle"]["final_sha256"]
    baseline=ROOT/"results/E-0021/conditional/runs/G05-u12-dev.jsonl"
    assert sha(baseline)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
    allrows["G05"]={r["name"]:r for r in rows(baseline)}
    scores["G05"]=sum(r["success"] for r in allrows["G05"].values())
    comparisons={}
    for a,b in (("G05","D01-H-cycle"),("D01-hi","D01-pre-H"),("D01-pre-H","D01-H-cycle"),
                ("D01-pre-P","D01-P-cycle"),("D01-C-cycle","D01-P-cycle"),
                ("D01-H-independent","D01-H-cycle"),("D01-own-independent","D01-H-cycle"),
                ("D02-Cgoal","D01-P-cycle"),("D01-H-cycle","D02-H-no-turn")):
        x,y=allrows[a],allrows[b]
        comparisons[a+" -> "+b]=dict(gain=sum(y[k]["success"]>x[k]["success"] for k in names),
                loss=sum(x[k]["success"]>y[k]["success"] for k in names),
                different_traces=sum(x[k]["moves"]!=y[k]["moves"] for k in names))
    h["selection"]=dict(mode=mode,scores=scores,paired=comparisons)
    h["received_handoff_sha256"]=sha(source)
    h["archived_verifier_runner_sha256"]=h["runner_sha256"]
    h["runner_sha256"]=sha(HERE/"run_v01.py")
    with (HERE/"V01-pins.json").open("x",encoding="utf-8") as file:
        json.dump(h,file,indent=2)
    print("Selected",mode,h["score"],h["runtime"]["results/E-0074/"+h["weights"]])

if __name__=="__main__":
    main()
