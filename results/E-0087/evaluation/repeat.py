"""F87-V. Independent E18-dev driver, from the reviewer’s frozen manifest."""
from collections import Counter
from dataclasses import fields
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
import sys

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=EXP.parents[1]
OUT=HERE/"F87-V"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
DEV_HASH="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]


def put(p,obj):
    with p.open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)


def main():
    frozen=json.loads((OUT/"freeze.json").read_bytes())
    def check():
        return sha(DEV)==DEV_HASH and all(sha(ROOT/p)==v for p,v in frozen["hashes"].items())
    assert check()
    weights,reference=ROOT/frozen["weights"],ROOT/frozen["trace"]
    assert weights.is_relative_to(EXP) and reference.is_relative_to(EXP)
    sys.path[:0]=[str(EXP),str(ROOT/"results/E-0018"),str(ROOT)]
    spec=importlib.util.spec_from_file_location("e87_frozen_actor",EXP/"policy_impl.py")
    actor_module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(actor_module)
    import scipy
    import numpy as np
    import torch
    from maze.levels import Level
    from maze.environment import Environment, Status
    from maze.interface import Move
    from policy import BlindView
    assert {f.name for f in fields(BlindView)}=={"memory","window","position","dx","dy","last_move","moved","fuel_distance","repair_distance"}
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    put(OUT/"start.json",dict(cpu_threads=1,device="cpu",inference="argmax",utc=datetime.now(timezone.utc).isoformat(),
                              python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__))
    panel=rows(DEV)
    archive=rows(reference)
    refs={r["name"]:r for r in archive}
    assert len(panel)==len(refs)==len(archive)==100 and set(refs)=={r["name"] for r in panel}
    code={m:str(i) for i,m in enumerate(Move)}
    stops,families,totals=Counter(),Counter(),Counter()
    diffs=[]
    with (OUT/"calls.jsonl").open("x",encoding="utf-8") as calls,(OUT/"episodes.jsonl").open("x",encoding="utf-8") as tapes,torch.inference_mode():
        for r in panel:
            name=r["name"]
            calls.write(json.dumps(dict(name=name,utc=datetime.now(timezone.utc).isoformat()))+"\n")
            calls.flush()
            e=Environment(Level.parse("\n".join([name,f'{r["fuel"]} {r["health"]}',*r["grid"]])))
            policy=actor_module.load_policy(weights)
            actions=[]
            while e.status is Status.RUNNING:
                move=policy(BlindView.observe(e.view))
                actions.append(code[move])
                e.step(move)
            win=int(e.status is Status.SUCCESS)
            row=dict(name=name,family=r["family"],status=e.status.name,success=win,steps=e.steps,moves="".join(actions),
                     refuels=e.refuels,repairs=e.repairs)
            tapes.write(json.dumps(row)+"\n")
            tapes.flush()
            diff=[k for k in row if row[k]!=refs[name].get(k)]
            if diff:
                diffs.append(dict(name=name,fields=diff))
            families[r["family"]]+=win
            stops[e.status.name]+=1
            totals.update(maps=1,success=win,commands=e.steps,refuels=e.refuels,repairs=e.repairs,successful_steps=e.steps*win)
    put(OUT/"verdict.json",dict(exact=not diffs,hashes_unchanged=check(),totals=totals,stops=stops,families=families,
                                differences=diffs,sha256=sha(OUT/"episodes.jsonl")))
    assert not diffs and check()


if __name__=="__main__":
    main()
