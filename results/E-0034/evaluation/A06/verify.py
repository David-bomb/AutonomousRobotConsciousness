"""Independent CPU rollout followed by passive replay of the archived actions."""
import dataclasses
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
DEV=ROOT/"results/E-0018/data/dev.jsonl"
BANK_SHA="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
FIELDS=("memory","window","position","dx","dy","fuel_distance","repair_distance","last_move","moved")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(value):
    return json.dumps(value,ensure_ascii=True,separators=(",",":")).encode("ascii")


def append(stream,record):
    stream.write(json.dumps(record,ensure_ascii=False)+"\n")
    stream.flush()


def view_digest(view):
    values=[getattr(view,field) for field in FIELDS]
    values[7]=None if values[7] is None else values[7].name
    return hashlib.sha256(encode(values)).hexdigest()


def obs_digest(o):
    values=(o.memory,o.window,o.position,o.dx,o.dy,o.fuel_distance,o.repair_distance,
            None if o.last_move is None else o.last_move.name,o.moved)
    return hashlib.sha256(encode(values)).hexdigest()


def explain(stage,policy,v,a,step,extra):
    if stage=="C06":
        old,target,data=policy.inputs(v)
        extra["original"]+=str(old)
        if data is not None:
            alt,features,k,r,st,certain=data
            prob=float(policy.head(torch.from_numpy(features)).double().sigmoid())
            extra["offers"].append([step,target,k,r,old,alt,st,certain,round(prob,8),int(a==alt)])
    if stage=="A06":
        ctx,prior,actions=policy.encoder.encode(v)
        allowed=prior>-999
        indices=np.flatnonzero(allowed & (actions==a))
        delta=3*policy.net.select(torch.from_numpy(ctx)).tanh().numpy()
        scores=(prior+np.r_[0.,delta])[indices]
        winners=indices[scores==scores.max()]
        extra["choices"]+=str(winners[0]) if len(winners)==1 else "T"
        extra["proposal_sources"].append("".join(map(str,indices))+"/"+ "".join(map(str,winners)))
        extra["offered"]["Z"]+=int(allowed[1])
        extra["offered"]["corridor"]+=int(allowed[2])


def read_lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def run(out):
    cfg=json.loads((HERE/"stage.json").read_text(encoding="utf-8"))
    stage=cfg["stage"]
    model_dir=ROOT/"results"/cfg["experiment"]
    if sha(DEV)!=BANK_SHA:
        raise ValueError("unexpected dev bank")
    for relative,digest in cfg["pins"].items():
        if sha(ROOT/relative)!=digest:
            raise ValueError(f"pin mismatch: {relative}")
    sys.path[:0]=[str(model_dir),str(ROOT/"results/E-0018"),str(ROOT)]
    from maze.environment import Environment, Status
    from maze.levels import Level
    from policy import BlindView, MOVES
    assert tuple(f.name for f in dataclasses.fields(BlindView))==FIELDS
    spec=importlib.util.spec_from_file_location("verified_candidate",model_dir/"policy_impl.py")
    actor_module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(actor_module)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
    maps=read_lines(DEV)
    assert len(maps)==len({r["name"] for r in maps})==100

    def new_env(row):
        source="\n".join((row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]))
        return Environment(Level.parse(source),health_period=2)

    rows={}
    panel={}
    with (out/"episodes.jsonl").open("x",encoding="utf-8") as log, gzip.open(out/"inputs.jsonl.gz","wt",encoding="utf-8") as inputs, torch.inference_mode():
        for row in maps:
            env=new_env(row)
            actor=actor_module.load_policy(ROOT/cfg["weights"])
            actions=[]
            hashes=[]
            extra=({"original":"","offers":[]} if stage=="C06" else
                   {"choices":"","offered":{"Z":0,"corridor":0},"proposal_sources":[]} if stage=="A06" else {})
            while env.status is Status.RUNNING:
                v=BlindView.observe(env.view)
                hashes.append(view_digest(v))
                move=actor(v)
                a=MOVES.index(move)
                explain(stage,actor,v,a,env.steps,extra)
                actions.append(str(a))
                env.step(move)
            result=dict(name=row["name"],family=row["family"],status=env.status.name,
                        success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(actions),
                        refuels=env.refuels,repairs=env.repairs,**extra)
            append(log,result)
            append(inputs,dict(name=row["name"],sha256=hashes))
            rows[row["name"]]=result
            panel[row["name"]]=hashes

    refpath=ROOT/cfg["reference"]
    if sha(refpath)!=cfg["reference_sha256"]:
        raise ValueError("reference records changed")
    reference=read_lines(refpath)
    assert len(reference)==100 and {r["name"] for r in reference}==rows.keys()
    by_name={r["name"]:r for r in reference}
    differences=[]
    families={}
    total_inputs=0
    with (out/"comparison.jsonl").open("x",encoding="utf-8") as cmp:
        for row in maps:
            name=row["name"]
            ours=rows[name]
            old=by_name[name]
            common=[k for k in ours if k in old]
            diff=[k for k in common if ours[k]!=old[k]]
            first_bad=None
            env=new_env(row)
            for step,action in enumerate(old["moves"]):
                if env.status is not Status.RUNNING:
                    diff.append("reference_steps_after_terminal")
                    break
                digest=obs_digest(env.view)
                if first_bad is None and (step>=len(panel[name]) or digest!=panel[name][step]):
                    first_bad=step
                env.step(MOVES[int(action)])
            if first_bad is None and len(panel[name])!=len(old["moves"]):
                first_bad=min(len(panel[name]),len(old["moves"]))
            if first_bad is not None:
                diff.append("reconstructed_inputs")
            for f,val in (("status",env.status.name),("steps",env.steps),("refuels",env.refuels),("repairs",env.repairs)):
                if ours[f]!=val:
                    diff.append("replay_"+f)
            total_inputs+=len(panel[name])
            if diff:
                differences.append(name)
            group=families.setdefault(row["family"],[0,0])
            group[0]+=ours["success"]
            group[1]+=1
            append(cmp,dict(name=name,steps=len(panel[name]),compared_fields=common,
                            first_different_input=first_bad,differences=diff))
    summary=dict(stage=stage,candidate=cfg["weights"],weights_sha256=sha(ROOT/cfg["weights"]),
                 maps=100,score=sum(r["success"] for r in rows.values()),families=families,inputs=total_inputs,
                 identical=100-len(differences),differences=differences,bank_sha256=BANK_SHA,
                 runner_sha256=sha(Path(__file__)),config_sha256=sha(HERE/"stage.json"),torch=str(torch.__version__))
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary,flush=True)
    if differences:
        raise RuntimeError("see comparison.jsonl")


if __name__=="__main__":
    output=HERE/"data"
    output.mkdir(exist_ok=False)
    try:
        run(output)
    except Exception:
        (output/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
