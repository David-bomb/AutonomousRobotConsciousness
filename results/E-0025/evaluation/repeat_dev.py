"""Shared independent replay. Only a fixed registered intake and the E-0018 dev bank."""
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time

RESULTS=Path(__file__).resolve().parents[2]
ROOT=RESULTS.parent
DEV=RESULTS/"E-0018/data/dev.jsonl"
DEV_HASH="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
OBS_HASH="7ba3f58990515b438311ffe8f4e29a269bb67523e71633712cd5ffa7adedaa2e"

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def save(path,data):
    with path.open("x",encoding="utf-8") as file:
        json.dump(data,file,ensure_ascii=False,indent=2,allow_nan=False)
        file.write("\n")

def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]

def keyed(items):
    result={r["name"]:r for r in items}
    if len(result)!=len(items) or len(result)!=100:
        raise ValueError(f"Expected 100 unique names, got {len(result)}")
    return result

def paired(old,new):
    assert set(old)==set(new)
    records=[]
    for n,left in old.items():
        right=new[n]
        moves_a,moves_b=left["moves"],right["moves"]
        first=next((i+1 for i,(a,b) in enumerate(zip(moves_a,moves_b)) if a!=b),None)
        if first is None and len(moves_a)!=len(moves_b):
            first=min(len(moves_a),len(moves_b))+1
        records.append(dict(name=n,family=right["family"],before=left["status"],after=right["status"],first_diff=first,
                            step_delta=right["steps"]-left["steps"]))
    return dict(n_before=sum(v["status"]=="SUCCESS" for v in old.values()),n_after=sum(v["status"]=="SUCCESS" for v in new.values()),
                gained=sum(v["before"]!="SUCCESS" and v["after"]=="SUCCESS" for v in records),
                lost=sum(v["before"]=="SUCCESS" and v["after"]!="SUCCESS" for v in records),
                changed=sum(v["first_diff"] is not None for v in records),maps=records)

def execute(intake):
    import numpy as np
    import scipy
    import torch
    spec=json.loads(intake.read_bytes())
    epoch=RESULTS/spec["arm"]
    assert intake.parent==epoch/"evaluation"
    checks={RESULTS/p:h for p,h in spec["inputs"].items()}
    assert sha(DEV)==DEV_HASH
    assert (RESULTS/"E-0018/policy.py") in checks and checks[RESULTS/"E-0018/policy.py"]==OBS_HASH
    actor_path=RESULTS/spec["actor"]
    weights_path=RESULTS/spec["weights"]
    ref_path=RESULTS/spec["reference"]
    assert all(p in checks for p in (actor_path,weights_path,ref_path))
    assert all(p.resolve().is_relative_to(RESULTS.resolve()) and sha(p)==h for p,h in checks.items())
    cases=rows(DEV)
    assert sorted(Counter(v["family"] for v in cases).values())==[10]*10
    expected=keyed(rows(ref_path))
    assert set(expected)==set(keyed(cases))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    sys.path[:0]=[str(actor_path.parent),str(RESULTS/"E-0018"),str(ROOT)]
    from maze.levels import Level
    from maze.environment import Environment, Status
    from maze.interface import Move
    from policy import BlindView
    module_spec=importlib.util.spec_from_file_location("verified_physical_policy",actor_path)
    actor_module=importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(actor_module)
    order=tuple(Move)
    assert len(order)==8
    out=intake.parent/spec["run"]
    out.mkdir(exist_ok=False)
    save(out/"started.json",dict(run=spec["run"],start_utc=time.time(),intake_sha256=sha(intake)))
    try:
        # Metadata is recorded before the first environment exists.
        save(out/"inputs.json",dict(receipt=spec,driver=sha(Path(__file__)),python=platform.python_version(),torch=str(torch.__version__),
             numpy=np.__version__,scipy=scipy.__version__,device="cpu",threads=1,interop_threads=1,dev_sha256=DEV_HASH,
             order=[m.name for m in order],physics={k:sha(ROOT/"maze"/(k+".py")) for k in ("levels","environment","interface","memory","grid")}))
        new={}
        mismatches=[]
        with torch.inference_mode(),(out/"outcomes.jsonl").open("x",encoding="utf-8") as file:
            for case in cases:
                net=actor_module.load_policy(weights_path)
                level=Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]]))
                env=Environment(level)
                moves=[]
                while env.status is Status.RUNNING:
                    act=net(BlindView.observe(env.view))
                    if type(act) is not Move:
                        raise TypeError("Expected physical Move")
                    moves.append(str(order.index(act)))
                    env.step(act)
                record=dict(name=case["name"],family=case["family"],status=env.status.name,
                      steps=env.steps,success=int(env.status is Status.SUCCESS),refuels=env.refuels,repairs=env.repairs,moves="".join(moves))
                original=expected[case["name"]]
                assert {"moves","steps","status"}<=original.keys()
                different=[k for k in record if k in original and original[k]!=record[k]]
                if different:
                    mismatches.append({"name":case["name"],"fields":different})
                new[record["name"]]=record
                file.write(json.dumps(record)+"\n")
                file.flush()
        assert all(sha(p)==h for p,h in checks.items())
        counts={f:sum(v["success"] for v in new.values() if v["family"]==f) for f in sorted({v["family"] for v in new.values()})}
        result=dict(run=spec["run"],success=sum(counts.values()),matches=100-len(mismatches),mismatches=mismatches,by_family=counts,
                    statuses=Counter(v["status"] for v in new.values()),outcomes_sha256=sha(out/"outcomes.jsonl"))
        save(out/"result.json",result)
        print(json.dumps(result))
    except BaseException as e:
        save(out/"failed.json",{"error":repr(e)})
        raise

if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    if len(sys.argv)!=2 or sys.argv[1] not in ("E-0025","E-0026","E-0027","E-0028","E-0029"):
        raise ValueError("Expected registered arm")
    execute(RESULTS/sys.argv[1]/"evaluation/intake.json")

