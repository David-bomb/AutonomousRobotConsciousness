"""Registered RG stages. Native levels only from the two fixed bank paths."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"

import numpy as np
import torch
from policy_impl import BASE, HERE, ROOT, PINS, BlindView, MOVES, Head, Policy, dependencies
from maze.environment import Environment, Status
from maze.levels import Level


BANKS={"train":(ROOT/"results/E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
       "dev":(ROOT/"results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
OLD=BASE.with_name("rl-08.jsonl")
LIMIT=int(.6*2**30)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bank(split):
    path,digest=BANKS[split]
    if sha(path)!=digest:
        raise ValueError(f"{split} digest mismatch")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path,value):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(value,ensure_ascii=False)+"\n")


def logits(head,z,base,device):
    return head(torch.as_tensor(z,device=device),torch.as_tensor(base,device=device))


def trip(row,head,frozen,mode,rng=None,diagnose=False):
    env=Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))
    policy=Policy(head,frozen,mode)
    device=head.linear.weight.device
    moves,old,admit,active,labels=[],[],[],[],[]
    counts=Counter()
    example=None
    while env.status is Status.RUNNING:
        view=BlindView.observe(env.view)
        base,z,on,use,p,(err,disagree,different)=policy.encode(view)
        origin=int(base.argmax())
        action=origin
        if use:
            with torch.no_grad():
                score=logits(head,z,base,device)
                action=int(score.argmax())
                if rng is not None:
                    prob=(score/.75).softmax(-1).cpu().numpy().astype(float)
                    action=int(rng.choice(len(MOVES),p=prob/prob.sum()))
                    labels.append((z,base,action))
                if diagnose:
                    uniform=z.copy()
                    uniform[:,0]=z[:,1]
                    unscaled=z.copy()
                    unscaled[:,0]*=1+.25*err
                    raw_action=int(logits(head,uniform,base,device).argmax())
                    fit_action=int(logits(head,unscaled,base,device).argmax())
                    counts[f"votes_disagree_{int(disagree)}_readings_differ_{int(different)}"]+=1
                    counts["reweight_changes_move"]+=int(raw_action!=fit_action)
                    counts["attenuation_changes_move"]+=int(fit_action!=action)
                    counts["full_vs_uniform_changes_move"]+=int(raw_action!=action)
            if example is None and action!=origin:
                example=dict(step=env.steps,position=view.position,goal_delta=[view.dx,view.dy],
                    fuel_distance=view.fuel_distance,repair_distance=view.repair_distance,
                    ring_probability=p,min_error=err,base=origin,action=action,
                    fitted_votes=z[:,0].tolist(),uniform_votes=z[:,1].tolist())
        moves.append(str(action))
        old.append(str(origin))
        admit.append("1" if on else "0")
        active.append("1" if use else "0")
        env.step(MOVES[action])
    return dict(name=row["name"],family=row["family"],status=env.status.name,
        success=int(env.status is Status.SUCCESS),steps=env.steps,refuels=env.refuels,repairs=env.repairs,
        moves="".join(moves),base="".join(old),admit="".join(admit),active="".join(active),
        same_view=dict(counts),first_difference=example),labels


def evaluate(out,stage,head,frozen,mode):
    rows=[]
    for row in bank("dev"):
        result,_=trip(row,head,frozen,mode,diagnose=(stage=="RG03"))
        write(out/"dev.jsonl",result)
        rows.append(result)
    total=sum(r["success"] for r in rows)
    families={k:sum(r["success"] for r in rows if r["family"]==k) for k in sorted({r["family"] for r in rows})}
    checks=dict(total=total,families=families)
    if stage=="RG00":
        if sha(OLD)!="8f6606c9252f9d82ee74c006b8531cb40f633322f03805868428b218ba7459a9":
            raise RuntimeError("reference records changed")
        old={r["name"]:r for r in map(json.loads,OLD.read_text(encoding="utf-8").splitlines())}
        checks["identical"]=sum(all(r[key]==old[r["name"]][key] for key in ("moves","status","success")) for r in rows)
    write(out/"score.json",checks)
    print(stage,checks,flush=True)
    if stage=="RG00" and (checks["identical"]!=100 or total!=59):
        raise RuntimeError("baseline identity failed")


def train(out,head,frozen,opt,rng,start,end):
    rows=bank("train")
    rings=[r for r in rows if r["family"]=="rings"]
    others=[r for r in rows if r["family"]!="rings"]
    for update in range(start,end+1):
        batch=[rings[i] for i in rng.choice(len(rings),6,replace=False)]
        batch.extend(others[i] for i in rng.choice(len(others),2,replace=False))
        before=[p.detach().clone() for p in head.parameters()]
        opt.zero_grad()
        probes=[]
        for row in batch:
            result,labels=trip(row,head,frozen,"full",rng)
            reward=result["success"]-.001*min(result["steps"],150)
            write(out/"train.jsonl",dict(**result,update=update,reward=reward))
            if not labels:
                continue
            zs,bs,actions=zip(*labels)
            z=torch.as_tensor(np.stack(zs),device="cuda")
            b=torch.as_tensor(np.stack(bs),device="cuda")
            a=torch.as_tensor(actions,device="cuda")[:,None]
            scores=head(z,b)/.75
            loss=-(reward-.5)*scores.log_softmax(-1).gather(1,a).sum()/8
            loss.backward()
            probes.append((z,b,scores.softmax(-1).detach()))
        norm=float(torch.nn.utils.clip_grad_norm_(head.parameters(),1))
        opt.step()
        with torch.no_grad():
            shift=max(float((p-old).abs().max()) for p,old in zip(head.parameters(),before))
            diffs=[]
            flips=0
            for z,b,previous in probes:
                after=(head(z,b)/.75).softmax(-1)
                diffs.append(float((after-previous).abs().max()))
                flips+=int((after.argmax(-1)!=previous.argmax(-1)).sum())
        change=max(diffs,default=0.)
        peak=torch.cuda.max_memory_reserved()
        metrics=dict(update=update,parameter_change=shift,physical_probability_change=change,
            flips=flips,states=sum(len(z) for z,_,_ in probes),grad_norm=norm,
            cuda=torch.cuda.get_device_name(),allocated=torch.cuda.max_memory_allocated(),reserved=peak)
        write(out/"updates.jsonl",metrics)
        print(metrics,flush=True)
        if peak>LIMIT or (update==1 and not (shift>0 and change>0)):
            raise RuntimeError("registered pilot or memory criterion failed")
        torch.save(dict(head=head.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,
                   update=update),out/"resume.pt")
    torch.save(head.state_dict(),out/"head.pt")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("RG00","RG01","RG02P","RG02T","RG03","RG04"))
    args=parser.parse_args()
    stage=args.stage
    out=HERE/"runs"/stage
    out.mkdir(parents=True,exist_ok=False)
    sources=[HERE/name for name in ("policy_impl.py","contours.py","run.py","protocol.md","hypothesis.md")]
    write(out/"manifest.json",dict(stage=stage,start=time.time(),torch=str(torch.__version__),
        sha256={str(p.relative_to(ROOT)):sha(p) for p in [*sources,*PINS]},banks={k:v[1] for k,v in BANKS.items()}))
    try:
        torch.set_num_threads(1)
        frozen=dependencies()
        torch.manual_seed(28022)
        head=Head()
        if stage in ("RG00","RG01"):
            torch.save(head.state_dict(),out/"head.pt")
            evaluate(out,stage,head.eval(),frozen,"off" if stage=="RG00" else "full")
        elif stage in ("RG02P","RG02T"):
            props=torch.cuda.get_device_properties(0)
            torch.cuda.set_per_process_memory_fraction(min(1.,LIMIT/props.total_memory))
            head.cuda()
            opt=torch.optim.Adam(head.parameters(),lr=.02)
            rng=np.random.default_rng(28021)
            if stage=="RG02T":
                saved=torch.load(HERE/"runs/RG02P/resume.pt",map_location="cuda",weights_only=True)
                head.load_state_dict(saved["head"])
                opt.load_state_dict(saved["opt"])
                rng.bit_generator.state=saved["rng"]
            train(out,head,frozen,opt,rng,1 if stage=="RG02P" else 2,1 if stage=="RG02P" else 8)
        else:
            final=HERE/"runs/RG02T/head.pt"
            head.load_state_dict(torch.load(final,map_location="cpu",weights_only=True))
            if stage=="RG03":
                (out/"frozen.pt").write_bytes(final.read_bytes())
            evaluate(out,stage,head.eval(),frozen,"full" if stage=="RG03" else "uniform")
    except Exception:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    main()
