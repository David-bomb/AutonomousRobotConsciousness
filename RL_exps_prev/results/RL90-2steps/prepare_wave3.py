"""Apply the registered selection rule and freeze the candidate with its inference dependency hashes."""
from hashlib import sha256
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=Path("C:/Users/David/University/Diplom")
SURVEY=HERE/"survey";DIP=ROOT/"results/RL90-2steps"
SPLITS=["dev","reserve-a","reserve-b","reserve-c","reserve-d"]
FINALISTS=[("path-head",13,"paths",[]),("fork-risk",1,"risk",[.5,.2,1.,.4]),("rescue",3,"rescue",[.60,99])]
def encode(x):return (json.dumps(x,indent=2,sort_keys=True)+"\n").encode()
def digest(p):return sha256(p.read_bytes()).hexdigest()
def put(p,data):
    if p.exists():
        if p.read_bytes()!=data:raise ValueError(f"Frozen file differs: {p}")
    else:p.write_bytes(data)

def summary(version,num):
    totals=[]
    for split in SPLITS:
        folder=SURVEY/"action-search"/version/split
        rows=[json.loads(f.read_bytes()) for f in folder.glob(f"*.{num}.json")]
        if len({r["geometry"] for r in rows})!=100:raise ValueError(f"Incomplete {version} {split}")
        totals.append(sum(r["outcome"]=="SUCCESS" for r in rows))
    return totals

def main():
    baseline=summary("path-pilot",13)
    stats={v:summary(v,i) for v,i,_,_ in FINALISTS}
    promoted=[(sum(x[3:]),x[0],sum(x[1:3]),-j,v)
              for j,(v,i,k,cf) in enumerate(FINALISTS) if (x:=stats[v])[0]>=85 and
              sum(x[1:3])>=sum(baseline[1:3]) and sum(x[3:])>sum(baseline[3:])]
    winner=max(promoted)[-1] if promoted else None
    decision=dict(rule_sha256=digest(HERE/"wave3-plan.json"),splits=SPLITS,baseline=baseline,
                  candidates=stats,promoted=winner)
    put(HERE/"wave3-decision.json",encode(decision))
    if not winner:print(decision);return
    _,_,method,parameters=next(f for f in FINALISTS if f[0]==winner)
    if method=="paths":raise ValueError("Add the registered path-head loader before evaluating")
    folder=HERE/"wave3";folder.mkdir(exist_ok=True)
    wave1=HERE/"wave1";remote=DIP/"wave3"
    for f in ["policy.py","survey.dll","paths.dll","path-pilot.pt","departure_v2.py","survey-v2.dll","train-reserve-weights.json"]:
        put(folder/f,(wave1/f).read_bytes())
    src=(SURVEY/"path_model.py").read_text(encoding="utf8")
    begin=src.index('native="posterior.dll"');end=src.index("lib=ct.CDLL",begin)
    src=(src[:begin]+'native="paths.dll"\n'+src[end:]).replace('HERE/"paths.bin"','HERE.parent/"wave1"/"paths.bin"')
    put(folder/"path_model.py",src.encode())
    source=(SURVEY/"rescue_model.py").read_text(encoding="utf8").replace('os.environ.get("RL90_RESCUE","rescue.pt")','"rescue.pt"')
    put(folder/"rescue_model.py",source.encode())
    if method=="risk":
        for f in ["risk_model.py","fork-risk.pt"]:put(folder/f,(SURVEY/f).read_bytes())
    else:
        for f in ["spatial_model.py","spatial.dll","spatial-hard.pt","order_model.py","order.dll","order.pt",
                  "mission.py","fusion.py","spatial_policy.py","neighborhood.dll","rescue.pt"]:
            put(folder/f,(SURVEY/f).read_bytes())
        src=(SURVEY/"terrain_model.py").read_text(encoding="utf8").replace('HERE/"terrain.bin"','HERE.parent/"survey"/"terrain.bin"')
        put(folder/"terrain_model.py",src.encode())
    put(folder/"rl90_wave3.py",(HERE/"wave3_entry.py").read_bytes())
    put(folder/"selection.json",encode(dict(method=method,parameters=parameters,results=decision)))
    files={f.name:digest(f) for f in folder.iterdir() if f.is_file() and f.name!="seal.json"}
    files["../wave1/paths.bin"]=digest(wave1/"paths.bin")
    if method=="rescue":files["../survey/terrain.bin"]=digest(SURVEY/"terrain.bin")
    prior=json.loads((wave1/"seal.json").read_bytes())
    files.update({p:h for p,h in prior["files"].items() if p.startswith("../../")})
    for name,info in json.loads((HERE/"wave1-runtime.json").read_bytes())["files"].items():
        if not name.startswith("results/RL90-2steps/"):
            files[os.path.relpath(ROOT/name,remote).replace("\\","/")]=info["sha256"]
    for name,h in files.items():
        if name.startswith("../") and digest((remote/name).resolve())!=h:raise ValueError(name)
    extras=dict(prior["extra_train"]);big=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
    extras[os.path.relpath(big,remote).replace("\\","/")]=sha256(big.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    put(folder/"seal.json",encode(dict(entry="rl90_wave3",weights="selection.json",pythonpath=["."],files=files,extra_train=extras)))
    print(winner,decision,digest(folder/"seal.json"),flush=True)
if __name__=="__main__":main()
