"""L04 only. Fresh public actor and passive forward hook on each of 100 fixed dev trips."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
BRANCH=HERE.parent
RESULTS=BRANCH.parent
ROOT=RESULTS.parent
R=BRANCH/"runs"
sys.path.insert(0,str(RESULTS/"E-0022/evaluation"))
from repeat import sha, save, DEV, DEV_SHA
from compare import keyed, matched, weights, rows, I02, T00


def selected(phase,pattern):
    scores=rows(R/phase/"scores.jsonl")
    assert len(scores)==len(pattern) and [r["tag"] for r in scores]==pattern
    best=max(scores,key=lambda x:(x["success"],x["families"]["terraces"],-pattern.index(x["tag"])))
    path=R/phase/(best["tag"]+".pt")
    assert sha(path)==sha(R/phase/"frozen.pt")
    return best["tag"]


def run(out):
    import torch
    import numpy as np
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    teacher=selected("L01s",["epoch-05","epoch-10","epoch-20"])
    winner=selected("L02",["rl-04","rl-08"])
    ref=R/"L02"/(winner+".jsonl")
    weights_path=R/"L02/frozen.pt"
    meta=json.loads((R/"L02/inputs.json").read_bytes())
    pins={(I02/"frozen.pt" if n=="frozen.pt" else BRANCH/n):h for n,h in meta["hashes"].items()}
    assert sha(DEV)==DEV_SHA==meta["banks"]["dev"] and sha(T00)==meta["banks"]["train"]
    pins.update({weights_path:sha(weights_path),ref:sha(ref),RESULTS/"E-0018/policy.py":"7ba3f58990515b438311ffe8f4e29a269bb67523e71633712cd5ffa7adedaa2e"})
    assert all(sha(k)==v for k,v in pins.items())
    assert json.loads((HERE/"native-origin.json").read_bytes())["rebuilt"]==pins[BRANCH/"corridors.dll"]
    original=keyed(ref)
    baseline=keyed(R/"L00/initial.jsonl")
    historical=keyed(I02/"rl-08.jsonl")
    assert all(x["moves"]==historical[k]["moves"] and x["status"]==historical[k]["status"] for k,x in baseline.items())
    cases=rows(DEV)
    assert len(cases)==100 and set(original)=={r["name"] for r in cases}
    sys.path[:0]=[str(BRANCH),str(RESULTS/"E-0018"),str(ROOT)]
    from maze.levels import Level
    from maze.environment import Environment, Status
    from maze.interface import Move
    from policy import BlindView
    from policy_impl import load_policy
    moves=tuple(Move)
    save(out/"inputs.json",dict(train_sha256=meta["banks"]["train"],dev_sha256=DEV_SHA,selected=winner,teacher=teacher,
         python=sys.version,torch=str(torch.__version__),numpy=np.__version__,threads=1,device="cpu",order=[m.name for m in moves],
         sources={p.relative_to(RESULTS).as_posix():v for p,v in pins.items()},driver=sha(Path(__file__)),
         helpers={p:sha(RESULTS/"E-0022/evaluation"/p) for p in ["repeat.py","compare.py"]},
         physics={n:sha(ROOT/"maze"/(n+".py")) for n in ["levels","environment","interface","memory","grid"]}))
    result={}
    diff=[]
    with torch.inference_mode(), (out/"outcomes.jsonl").open("x",encoding="utf-8") as file:
        for case in cases:
            level=Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]]))
            env=Environment(level)
            act=load_policy(weights_path)
            observed=[]
            def trace(module,args,outputs):
                observed.append((float(outputs[1].sigmoid())>=.68,int(args[2].argmax()),int(outputs[0].argmax())))
            handle=act.net.register_forward_hook(trace)
            directions=[]
            while env.status is Status.RUNNING:
                move=act(BlindView.observe(env.view))
                index=moves.index(move)
                assert type(move) is Move and observed[-1][2]==index
                directions.append(str(index))
                env.step(move)
            handle.remove()
            assert len(observed)==env.steps
            assert all(active or a==b for active,a,b in observed)
            row=dict(name=case["name"],family=case["family"],status=env.status.name,success=int(env.status is Status.SUCCESS),
                     steps=env.steps,moves="".join(directions),active=sum(x[0] for x in observed),
                     overrides=sum(x[1]!=x[2] for x in observed),refuels=env.refuels,repairs=env.repairs)
            result[row["name"]]=row
            old=original[row["name"]]
            fields=[k for k in old if k in row and old[k]!=row[k]]
            if fields: diff.append(dict(map=row["name"],fields=fields))
            file.write(json.dumps(row)+"\n")
            file.flush()
    assert all(sha(k)==v for k,v in pins.items())
    params=[R/"L00/initial.pt",R/"L01s/frozen.pt",weights_path]
    nets=[weights(p) for p in params]
    original_base=weights(I02/"frozen.pt")
    assert all(torch.equal(net["base."+k],v) for net in nets for k,v in original_base.items())
    tensor={}
    for i in [1,2]:
        tensor[params[i-1].parent.name+" to "+params[i].parent.name]={k:float((v.double()-nets[i-1][k].double()).abs().max()) for k,v in nets[i].items()}
    bank={v["name"] for v in rows(T00)}
    train=rows(R/"L02/train.jsonl")
    assert len(train)==160 and all(v["name"] in bank for v in train) and not bank.intersection(result)
    pairs={tag:matched(keyed(p),result) for tag,p in {"L00":R/"L00/initial.jsonl","L01s":R/"L01s"/(teacher+".jsonl"),
                                                     "L03":R/"L03/no-sensor.jsonl"}.items()}
    save(out/"comparison.json",dict(pairs=pairs,max_abs_tensor_deltas=tensor,train_rows=len(train),unique_train=len({v["name"] for v in train}),
         stage_hashes={p.relative_to(BRANCH).as_posix():sha(p) for p in params}))
    by_family={}
    for family in sorted({v["family"] for v in result.values()}):
        group=[v for v in result.values() if v["family"]==family]
        by_family[family]=dict(success=sum(v["success"] for v in group),active_maps=sum(v["active"]>0 for v in group),
             active_steps=sum(v["active"] for v in group),override_maps=sum(v["overrides"]>0 for v in group),
             overrides=sum(v["overrides"] for v in group),total_steps=sum(v["steps"] for v in group))
    summary=dict(run="L04",maps=100,score=sum(v["success"] for v in result.values()),matches=100-len(diff),differences=diff,
                 outcomes=Counter(v["status"] for v in result.values()),by_family=by_family,outcomes_sha256=sha(out/"outcomes.jsonl"))
    save(out/"result.json",summary)
    print(json.dumps(summary))

if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    out=HERE/"L04"
    out.mkdir(exist_ok=False)
    save(out/"started.json",dict(run="L04",utc_epoch=time.time()))
    try:
        run(out)
    except BaseException as e:
        save(out/"failed.json",dict(exception=repr(e)))
        raise

