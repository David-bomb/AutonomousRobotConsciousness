"""Registered family gate runs. Only these two native episode banks can be opened."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from policy_impl import HERE,ROOT,FAMILIES,MOVES,BlindView,Model,Policy
from maze.environment import Environment,Status
from maze.levels import Level

BANKS={"train":("results/E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
       "dev":("results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
EXPERT=HERE.parent/"barriers/runs/H01/imitation.pt"
OLD=ROOT/"results/E-0020/itinerary/runs/I02/rl-08.jsonl"
J01T="fef6f091899a50a4fc49564afeaf6ce868e0c053d59d4bc41a0a9a0e5fc431a3"
sys.modules["e0021_gating_runtime"]=sys.modules[__name__]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bank(split):
    filename,digest=BANKS[split]
    path=ROOT/filename
    if sha(path)!=digest:
        raise ValueError(f"{split} digest mismatch")
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def environment(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def write(out,file,record):
    with (out/file).open("a",encoding="utf-8") as f:
        f.write(json.dumps(record,ensure_ascii=False)+"\n")


def restore(path):
    net=Model()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.eval()


def gpu():
    return dict(device=torch.cuda.get_device_name(),allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved())


def trip(row,net,mode="full",rng=None):
    agent=Policy(net)
    env=environment(row)
    trace,base_trace,gate_log,proposed,idx,table,choices=[],[],[],[],[],[],[]
    unique={}
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view)
        pr=agent.probs(v)
        permitted=pr[0]>=agent.threshold
        if mode=="off":
            permitted=False
        elif mode=="label":
            # Evaluation-only intervention. The actor has no family-label argument.
            permitted=row["family"]=="baffles"
        if permitted:
            old,alternative,x=agent.proposals(v,pr)
            if old!=alternative:
                with torch.no_grad():
                    raw=net.select(torch.from_numpy(x).to(agent.selector_device)).item()
                if rng is None:
                    use=raw>0
                else:
                    use=bool(rng.random()<1/(1+np.exp(-np.clip(raw/.8,-80,80))))
                    choices.append((x,int(use)))
                action=alternative if use else old
            else:
                action=old
        else:
            old=agent.base.inputs(v)[-1]
            alternative=action=old
        env.step(MOVES[action])
        key=pr.tobytes()
        slot=unique.get(key)
        if slot is None:
            slot=len(table)
            unique[key]=slot
            table.append([float(z) for z in pr])
        idx.append(slot)
        trace.append(str(action))
        base_trace.append(str(old))
        gate_log.append("1" if permitted else "0")
        proposed.append(str(alternative))
    row_out=dict(name=row["name"],family=row["family"],status=env.status.name,
                 success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(trace),
                 base_moves="".join(base_trace),admit="".join(gate_log),
                 proposed_moves="".join(proposed),prob_ids=idx,probabilities=table)
    return row_out,choices


def evaluate(out,tag,net,mode="full"):
    net.to("cpu").eval()
    rows=[]
    for row in bank("dev"):
        report,_=trip(row,net,mode)
        rows.append(report)
        write(out,tag+".jsonl",report)
    target=[r for r in rows if r["family"]=="baffles"]
    non=[r for r in rows if r["family"]!="baffles"]
    score=dict(tag=tag,success=sum(r["success"] for r in rows),baffles=sum(r["success"] for r in target),
               fp_cases=sum("1" in r["admit"] for r in non),tp_cases=sum("1" in r["admit"] for r in target),
               fp_steps=sum(r["admit"].count("1") for r in non),tp_steps=sum(r["admit"].count("1") for r in target),
               family={f:sum(r["success"] for r in rows if r["family"]==f) for f in FAMILIES})
    write(out,"scores.jsonl",score)
    print(tag,score["success"],"baffles",score["baffles"],"FP maps",score["fp_cases"],flush=True)
    return score


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["H10","H11-r1","H12","H13"])
    args=parser.parse_args()
    out=HERE/"runs"/args.stage
    out.mkdir(parents=True,exist_ok=False)
    write(out,"metadata.jsonl",dict(start=time.time(),stage=args.stage,banks=BANKS,torch=str(torch.__version__),
                                     code={p.name:sha(p) for p in HERE.glob("*.py")}))
    try:
        frozen={EXPERT:"d8f790f6782abf22b5a711711a8142343f75bf5d8f068ada000999e2739a290c",
                HERE.parent/"barriers/policy_impl.py":"17c055fad06ba8936a6fdaafc5d10c47cae741a9a90e41c8d4ff1e3ca40c4173",
                HERE.parent/"barriers/structures.py":"f13902f7af5d0b8a5d7a9f8c2489d6449244929be081276e97c16adb4da3c22a"}
        for path,digest in frozen.items():
            if sha(path)!=digest:
                raise ValueError(f"dependency changed: {path.name}")
        torch.set_num_threads(1)
        torch.manual_seed(21411)
        if args.stage in ("H11-r1","H12"):
            torch.cuda.set_per_process_memory_fraction(min(1.,.8*1024**3/torch.cuda.get_device_properties(0).total_memory))
            torch.cuda.reset_peak_memory_stats()
        if args.stage=="H10":
            net=Model()
            net.expert.load_state_dict(torch.load(EXPERT,map_location="cpu",weights_only=True))
            torch.save(net.state_dict(),out/"initial.pt")
            evaluate(out,"initial",net)
            a={r["name"]:(r["status"],r["moves"]) for r in map(json.loads,(out/"initial.jsonl").read_text().splitlines())}
            b={r["name"]:(r["status"],r["moves"]) for r in map(json.loads,OLD.read_text().splitlines())}
            if a!=b:
                raise RuntimeError("H10 diverged from I02")
            write(out,"match.jsonl",dict(matched=len(a),reference=sha(OLD)))
        elif args.stage=="H11-r1":
            from train_gate import fit_family
            fit_family(out)
        elif args.stage=="H12":
            from train_gate import fit_rl
            fit_rl(out)
        else:
            for mode in ("off","label"):
                evaluate(out,mode,restore(HERE/"runs/H12/frozen.pt"),mode)
        write(out,"metadata.jsonl",dict(status="finished",time=time.time()))
    except BaseException:
        write(out,"metadata.jsonl",dict(status="failed",time=time.time(),error=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()

