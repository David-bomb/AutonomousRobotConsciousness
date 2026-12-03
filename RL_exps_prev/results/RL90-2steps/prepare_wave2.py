"""Register a wave-two choice from complete development and training-side selection trips."""
from hashlib import sha256
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path("C:/Users/David/University/Diplom")
WAVE=HERE/"wave2"
REMOTE=ROOT/"results/RL90-2steps/wave2"
SURVEY=HERE/"survey"

def digest(p):return sha256(p.read_bytes()).hexdigest()
def put(name,contents):
    p=WAVE/name
    if p.exists() and p.read_bytes()!=contents:raise ValueError(f"Frozen file differs: {name}")
    if not p.exists():p.write_bytes(contents)
def encode(obj):return (json.dumps(obj,indent=2,sort_keys=True)+"\n").encode()
def summarize(version,index):
    result=[]
    for split in ("dev","reserve-a","reserve-b"):
        fold=SURVEY/"action-search"/version/split
        trips=[json.loads(p.read_bytes()) for p in sorted(fold.glob(f"*.{index}.json"))]
        if len({r["geometry"] for r in trips})!=100:raise ValueError(f"Incomplete {fold}")
        result.append(sum(r["outcome"]=="SUCCESS" for r in trips))
    return result

def main():
    rule=json.loads((HERE/"wave2-rule.json").read_bytes())
    baseline=summarize(*rule["baseline"])
    results={name:summarize(name,i) for name,i in rule["shortlist"]}
    eligible=[(sum(r),min(r[1:]),-j,name) for j,(name,i) in enumerate(rule["shortlist"])
              if (r:=results[name])[0]>=baseline[0] and sum(r[1:])>sum(baseline[1:])]
    if not eligible:
        report=dict(decision="No candidate promoted",splits=["dev","reserve-a","reserve-b"],
                    baseline=baseline,candidates=results,criterion=rule["selection"])
        path=HERE/"wave2-decision.json"
        raw=encode(report)
        if path.exists() and path.read_bytes()!=raw:raise ValueError("Decision differs from saved record")
        if not path.exists():path.write_bytes(raw)
        print(report);return
    winner=max(eligible)[-1];mission=winner.startswith("mission-")
    WAVE.mkdir(exist_ok=True)
    select=dict(method="mission" if mission else "paths",id=4 if mission else 13,
                splits=["dev","reserve-a","reserve-b"],rule=rule,baseline=baseline,candidates=results,
                parameters=[.48,.9,3.,.65,.4,.70,0.] if mission else [9,.52,.8,.7,.3,.8])
    put("selection.json",encode(select))
    for f in ["release_phase.py","departure_v2.py","phase.dll","lattice.dll","survey-v2.dll","train-phase-weights.json"]:
        put(f,(HERE/"departure"/f).read_bytes())
    for f in ["policy.py","survey.dll","paths.dll","path-head.pt"]:
        put(f,(SURVEY/f).read_bytes())
    src=(SURVEY/"path_model.py").read_text(encoding="utf8")
    begin=src.index('native="posterior.dll"');end=src.index("lib=ct.CDLL",begin)
    src=src[:begin]+'native="paths.dll"\n'+src[end:]
    src=src.replace('HERE/"paths.bin"','HERE.parent/"wave1"/"paths.bin"')
    put("path_model.py",src.encode())
    if mission:
        for f in ["spatial_model.py","spatial.dll","spatial-hard.pt","order_model.py","order.dll","order.pt","mission.py"]:
            put(f,(SURVEY/f).read_bytes())
        fusion=(SURVEY/"fusion.py").read_text(encoding="utf8")
        fusion=fusion[:fusion.index("def options():")].replace("from spatial_policy import joint_value\n","")
        fusion=fusion.replace('os.environ.get("RL90_FUSION_PATH","path-pilot.pt")','"path-head.pt"')
        fusion=fusion.replace('os.environ.get("RL90_IMAGE_MODEL","spatial.pt")','"spatial-hard.pt"')
        put("fusion.py",fusion.encode())
    put("rl90_wave2.py",(HERE/"wave2_entry.py").read_bytes())
    registered={p.name:digest(p) for p in WAVE.iterdir() if p.is_file() and p.name!="seal.json"}
    registered["../wave1/paths.bin"]=json.loads((HERE/"wave1/seal.json").read_bytes())["files"]["paths.bin"]
    old=json.loads((HERE/"wave1/seal.json").read_bytes())
    registered.update({p:h for p,h in old["files"].items() if p.startswith("../../")})
    for path,info in json.loads((HERE/"wave1-runtime.json").read_bytes())["files"].items():
        if path.startswith("results/RL90-2steps/"):continue
        registered[os.path.relpath(ROOT/path,REMOTE).replace("\\","/")]=info["sha256"]
    for path,h in registered.items():
        if path.startswith("../../") and digest((REMOTE/path).resolve())!=h:raise ValueError(path)
    sources=dict(old["extra_train"])
    p=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
    sources[os.path.relpath(p,REMOTE).replace("\\","/")]=sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    seal=dict(entry="rl90_wave2",weights="selection.json",pythonpath=["."],files=registered,extra_train=sources)
    put("seal.json",encode(seal));print(winner,results,baseline,digest(WAVE/"seal.json"),flush=True)

if __name__=="__main__":main()
