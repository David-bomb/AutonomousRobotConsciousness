"""Registered E-0021/H stages. Closed banks, native environment and raw outcomes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from policy_impl import HERE, ROOT, MOVES, BlindView, Network, Policy
from maze.environment import Environment, Status
from maze.levels import Level

BASE = ROOT/"results/E-0020/itinerary/runs/I02/frozen.pt"
ESTABLISHED = ROOT/"results/E-0020/itinerary/runs/I02/rl-08.jsonl"
BANKS = {"train":("results/E-0018/data/train.jsonl","e219d33909baff8134ad24dd7023ff5c9e851e8911ed26eef3fed9782b05ee65"),
         "extra":("results/E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
         "dev":("results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
TARGET = ("baffles","terraces")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bank(split):
    name,digest = BANKS[split]
    p = ROOT/name
    if sha(p)!=digest:
        raise ValueError(f"{split} digest mismatch")
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()]


def environment(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def write(out,file,record):
    with (out/file).open("a",encoding="utf-8") as f:
        f.write(json.dumps(record,ensure_ascii=False)+"\n")


def restore(path):
    net = Network()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net


def gpu():
    return dict(device=torch.cuda.get_device_name(),allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved())


def trip(row,net,mode="full",rng=None):
    agent = Policy(net,mode)
    env = environment(row)
    trace,base_trace,activations,choices = [],[],[],[]
    while env.status is Status.RUNNING:
        v = BlindView.observe(env.view)
        inp = agent.inputs(v)
        base,x,rule,style,kind,old = inp
        if style:
            with torch.no_grad():
                logits = agent.logits(inp)
                if rng is None:
                    action = int(logits.argmax())
                else:
                    probs = (logits/.7).softmax(-1).cpu().numpy().astype(float)
                    action = int(rng.choice(8,p=probs/probs.sum()))
                    choices.append((base,x,rule,action))
        else:
            action = old
        env.step(MOVES[action])
        trace.append(str(action))
        base_trace.append(str(old))
        activations.append(str(style))
    return dict(name=row["name"],family=row["family"],status=env.status.name,
                success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(trace),
                base_moves_on_inputs="".join(base_trace),active="".join(activations),
                changes=sum(a!=b for a,b in zip(trace,base_trace))),choices


def evaluate(out,tag,net,mode="full"):
    net = net.to("cpu").eval()
    results = []
    for row in bank("dev"):
        result,_ = trip(row,net,mode)
        write(out,tag+".jsonl",result)
        results.append(result)
    families = {}
    for family in sorted({r["family"] for r in results}):
        rows = [r for r in results if r["family"]==family]
        active = [r["steps"]-r["active"].count("0") for r in rows]
        families[family] = dict(success=sum(r["success"] for r in rows),
                                active_cases=sum(i>0 for i in active), active_steps=sum(active),
                                steps=sum(r["steps"] for r in rows),changes=sum(r["changes"] for r in rows))
    summary = dict(tag=tag, success=sum(r["success"] for r in results),
                   target=sum(families[f]["success"] for f in TARGET),families=families)
    write(out,"scores.jsonl",summary)
    print(tag,summary["success"],summary["target"],flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["H00","H01","H02","H03"])
    args = parser.parse_args()
    out = HERE/"runs"/args.stage
    out.mkdir(parents=True,exist_ok=False)
    write(out,"run.jsonl",dict(start=time.time(),stage=args.stage,banks=BANKS,
                               code={p.name:sha(p) for p in HERE.glob("*.py")}))
    try:
        torch.set_num_threads(1)
        torch.manual_seed(21131)
        if sha(BASE)!="2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695":
            raise ValueError("base weights mismatch")
        if sha(ROOT/"results/E-0020/itinerary/policy_impl.py")!="699f538527294dee81890fc216d015c5416c05f82b37a20a89cc079d35ad31bf":
            raise ValueError("base code mismatch")
        if args.stage in ("H01","H02"):
            device = torch.cuda.get_device_properties(0)
            torch.cuda.set_per_process_memory_fraction(min(1.,1024**3/device.total_memory))
            torch.cuda.reset_peak_memory_stats()
        if args.stage=="H00":
            net = Network()
            net.base.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
            torch.save(net.state_dict(),out/"initial.pt")
            # Verify the disabled correction against the original on a native train reset.
            from policy_impl import itinerary
            v = BlindView.observe(environment(bank("train")[0]).view)
            assert Policy(net,"off")(v)==itinerary.Policy(net.base)(v)
            evaluate(out,"initial",net)
        elif args.stage=="H01":
            from fit import imitation
            imitation(out)
        elif args.stage=="H02":
            from fit import reinforce
            reinforce(out)
        else:
            path = HERE/"runs/H02/frozen.pt"
            for mode in ("off","no_sensors"):
                evaluate(out,mode,restore(path),mode)
        write(out,"run.jsonl",dict(finish=time.time(),status="finished"))
    except BaseException:
        write(out,"run.jsonl",dict(finish=time.time(),status="failed",traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()

