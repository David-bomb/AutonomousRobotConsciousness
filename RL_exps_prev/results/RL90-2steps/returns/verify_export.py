"""Reconstruct selected physical trips from the exported scores, independent of the rollout runner."""
import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
from audit import HERE,ROOT,Environment,Level,MOVES,Status
import torch
torch.set_num_threads(1)

def digest(path):
    h=sha256()
    with path.open("rb") as f:
        while chunk:=f.read(1024*1024):
            h.update(chunk)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("runs")
    ap.add_argument("--unpacked")
    args=ap.parse_args()
    registration=json.loads((HERE/(args.tag+".json")).read_bytes())
    archive=HERE/(args.tag+".zip")
    assert digest(archive)==registration["archive_sha256"]
    if not args.unpacked:
        # Native DLLs remain locked for the life of the process on Windows.
        with TemporaryDirectory(prefix="returns-export-") as temp:
            with ZipFile(archive) as f:
                f.extractall(temp)
            subprocess.run([sys.executable,"-B",__file__,args.tag,args.runs,"--unpacked",temp],check=True)
        return
    logs=[json.loads(s) for s in (HERE/args.runs).read_bytes().splitlines()]
    cfg=registration["config"]
    bank={r["geometry"]:r for s in (ROOT/"results/E-0016/data/dev.jsonl").read_bytes().splitlines() if (r:=json.loads(s))}
    parts={}
    for r in logs:
        key=(r["baseline"]["status"]=="SUCCESS",r["trips"][cfg]["status"]=="SUCCESS")
        parts.setdefault(key,[]).append(r)
    cases=[r for k in sorted(parts) for r in sorted(parts[k],key=lambda e:e["geometry"])[:3]]
    location=Path(args.unpacked)
    for item,expected in registration["local"].items():
        assert digest(location/item)==expected
    for item,expected in registration["external"].items():
        assert digest(ROOT/item)==expected
    sys.path.insert(0,str(location/"returns"))
    scorer=import_module("scorer")
    assert Path(scorer.__file__).resolve().is_relative_to(location)
    policy=scorer.load(cfg)
    selected=[]
    for r in cases:
        row=bank[r["geometry"]]
        env=Environment(Level.parse("\n".join((row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]))))
        prior=(None,None)
        actions=[]
        while env.status is Status.RUNNING:
            v=env.view
            scores=policy.decide(v,prior)
            assert len(scores)==8
            a=int(scores.argmax())
            prior=v.fuel_distance,v.repair_distance
            env.step(MOVES[a])
            actions.append(str(a))
        observed="".join(actions)
        expected=r["trips"][cfg]
        assert observed==expected["actions"] and env.status.name==expected["status"],r["name"]
        selected.append(dict(name=r["name"],status=env.status.name,steps=len(actions),
                             actions_sha256=sha256(observed.encode()).hexdigest()))
    record=dict(config=cfg,archive_sha256=digest(archive),source=digest(HERE/args.runs),
                maps=len(selected),steps=sum(n["steps"] for n in selected),episodes=selected)
    (HERE/(args.tag+"-export-check.json")).write_text(json.dumps(record,indent=2))
    print(record["maps"],record["steps"],flush=True)
if __name__=="__main__":
    main()
