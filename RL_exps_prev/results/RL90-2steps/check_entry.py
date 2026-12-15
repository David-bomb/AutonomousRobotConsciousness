"""Check a deployed policy entry point against already recorded development actions."""
import argparse
import json
import os
from pathlib import Path
import sys

from prepare_wave3 import ROOT, digest

def verify(wave, receipt, fingerprint,root):
    root=root.resolve()
    folder=root/"results/RL90-2steps"
    os.environ["DIPLOM_ROOT"]=str(root)
    sys.path.insert(0,str(folder/"verify"))
    import evaluate
    seal=folder/f"wave{wave}"/"seal.json"
    assert digest(seal)==fingerprint
    evaluate.setup(seal)
    raw=(root/"results/E-0016/data/dev.jsonl").read_bytes().splitlines()
    expect={r["geometry"]:r for r in map(json.loads,receipt.read_bytes().splitlines())}
    steps=0
    for line in raw[:4]:
        r=json.loads(line)
        ref=expect[r["geometry"]]
        env=evaluate.Environment(evaluate.Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]])),health_period=2)
        model=evaluate.loader(evaluate.weights)
        evaluate.marker(model,(None,None))
        for action in bytes.fromhex(ref["actions"]):
            view=env.view
            choice,scores=evaluate.decide(model,view)
            assert choice==action,(r["name"],env.steps,action,choice)
            evaluate.marker(model,(view.fuel_distance,view.repair_distance))
            env.step(evaluate.MOVES[choice])
        assert env.status.name==ref["outcome"] and env.steps==ref["steps"]
        steps+=env.steps
    other=[m.__file__ for m in tuple(sys.modules.values()) if getattr(m,"__file__",None)
           and root!=ROOT.resolve() and Path(m.__file__).resolve().is_relative_to(ROOT.resolve())
           and "site-packages" not in Path(m.__file__).parts and "venv" not in Path(m.__file__).parts]
    if other:raise ValueError(("Program fell back to unrelated working tree",other))
    print(f"Deployed wave {wave}, first four dev starts: {steps} matching actions; seal {fingerprint}.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("wave",type=int)
    p.add_argument("receipt",type=Path)
    p.add_argument("fingerprint")
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    verify(a.wave,a.receipt,a.fingerprint,a.root)
