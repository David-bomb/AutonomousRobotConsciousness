"""Native paired-return experiments with frozen CPU experts and a CUDA physical gate."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"results/E-0018")]
from maze.environment import Environment, Status
from maze.grid import wave
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Encoder, Network
import numpy as np
import torch

RUNS=HERE/"runs"
BANKS={"train":(ROOT/"results/E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
       "dev":(ROOT/"results/E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
WEIGHTS={"guard":(ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt","a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"),
         "dense":(ROOT/"results/E-0032/runs/Z02/frozen.pt","ad913f01adf9af56c3081ac5824341341074be52bc885d75c873008b0b0fe424")}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding="utf-8")


def append(p,v):
    with p.open("a",encoding="utf-8") as f:f.write(json.dumps(v,ensure_ascii=False)+"\n")


def bank(key):
    path,digest=BANKS[key]
    if sha(path)!=digest:raise ValueError("unapproved bank")
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def initial():
    torch.manual_seed(34001)
    net=Network()
    for module,(path,digest) in WEIGHTS.items():
        if sha(path)!=digest:raise ValueError("expert hash mismatch")
        getattr(net,module).load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net.eval()


def episode(row,net,mode,*,rng=None,progress=False):
    level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    env=Environment(level);enc=Encoder(net,mode)
    device=next(net.select.parameters()).device
    trace=[];items=[];reason=[];offered=Counter();sources=[]
    while env.status is Status.RUNNING:
        ctx,prior,actions=enc.encode(BlindView.observe(env.view))
        alt=prior[1:]>-999
        offered["Z"]+=int(alt[0]);offered["corridor"]+=int(alt[1])
        a=int(actions[0])
        if alt.any():
            args=[torch.as_tensor(v,device=device) for v in (ctx,prior,actions)]
            with torch.no_grad():logits=net(*args)
            if rng is None:a=int(logits.argmax())
            else:
                p=(logits/.7).softmax(-1).cpu().numpy().astype(float)
                a=int(rng.choice(8,p=p/p.sum()))
                items.append((ctx,prior,actions,a))
        providers=np.flatnonzero((prior>-999) & (actions==a))
        if len(providers)>1:
            with torch.no_grad():
                delta=3*net.select(args[0]).tanh().cpu().numpy()
            scores=(prior+np.r_[0.,delta])[providers]
            winners=providers[scores==scores.max()]
        else:
            winners=providers
        sources.append("".join(map(str,providers))+"/"+ "".join(map(str,winners)))
        reason.append(str(winners[0]) if len(winners)==1 else "T")
        trace.append(str(a));env.step(MOVES[a])
    success=int(env.status is Status.SUCCESS)
    result=dict(name=row["name"],family=row["family"],success=success,status=env.status.name,
        moves="".join(trace),choices="".join(reason),proposal_sources=sources,steps=env.steps,offered=dict(offered))
    if progress:
        geo={p:d for p,d,_ in wave(level.grid,[level.goal])}
        start=geo[level.start];end=geo[env.position]
        result["reward"]=success+.10*max(-1.,min(1.,(start-end)/max(1,start)))-.001*min(env.steps,150)
    return result,items


def evaluate(net,mode,out,tag):
    rows=[]
    for row in bank("dev"):
        result,_=episode(row,net,mode)
        append(out/f"{tag}.jsonl",result);rows.append(result)
    sizes=sum(r["steps"] for r in rows if r["success"])
    score=dict(tag=tag,success=sum(r["success"] for r in rows),successful_steps=sizes,
        families=dict(Counter(r["family"] for r in rows if r["success"])),
        reasons=dict(Counter(r["status"] for r in rows)),
        changed=sum(len(r["choices"])-r["choices"].count("0") for r in rows))
    append(out/"scores.jsonl",score)
    if mode=="off":
        expected={r["name"]:r for r in (json.loads(s) for s in (ROOT/
            "results/E-0021/conditional/runs/G05-u12-dev.jsonl").read_text(encoding="utf-8").splitlines())}
        diff=[r["name"] for r in rows if (r["moves"],r["status"])!=
            (expected[r["name"]]["moves"],expected[r["name"]]["status"])]
        write(out/"base-comparison.json",dict(maps=len(rows),differences=diff))
        if diff:raise ValueError("G05 baseline changed")
    return score["success"],-sizes


def train(net,opt,rng,start,end,out,pilot):
    data=bank("train");families={f:[r for r in data if r["family"]==f] for f in sorted({r["family"] for r in data})}
    for u in range(start,end+1):
        maps=[group[int(rng.integers(len(group)))] for group in families.values()]
        previous=[p.detach().clone() for p in net.select.parameters()]
        opt.zero_grad();panel=[];differences=[];panel_ids=[];distinct_traces=0
        for row in maps:
            control,_=episode(row,net,"off",progress=True)
            result,items=episode(row,net,"both",rng=rng,progress=True)
            advantage=result["reward"]-control["reward"];differences.append(advantage)
            distinct_traces+=result["moves"]!=control["moves"]
            append(out/"train.jsonl",dict(update=u,control=control,sampled=result,advantage=advantage))
            if not items:continue
            ctx,prior,actions,chosen=zip(*items)
            args=[torch.as_tensor(np.stack(v),device="cuda") for v in (ctx,prior,actions)]
            logits=net(*args)
            indices=torch.tensor(chosen,device="cuda")[:,None]
            loss=-advantage*(logits/.7).log_softmax(-1).gather(1,indices).sum()/len(maps)
            loss.backward()
            panel.append(([a[:16] for a in args],logits[:16].detach()))
            for c,p,a,_ in items[:16]:
                panel_ids.append(hashlib.sha256(c.tobytes()+p.tobytes()+a.tobytes()).hexdigest())
        norm=float(torch.nn.utils.clip_grad_norm_(net.select.parameters(),1.))
        opt.step()
        with torch.no_grad():
            change=max(float((p-old).abs().max()) for p,old in zip(net.select.parameters(),previous))
            after=[net(*args) for args,_ in panel]
            dp=max((float(((new/.7).softmax(-1)-(old/.7).softmax(-1)).abs().max())
                for new,(_,old) in zip(after,panel)),default=0.)
            flips=sum(int((new.argmax(-1)!=old.argmax(-1)).sum()) for new,(_,old) in zip(after,panel))
        append(out/"updates.jsonl",dict(update=u,weights=change,probabilities=dp,flips=flips,norm=norm,
            paired_advantages=differences,nonzero_pairs=int(np.count_nonzero(differences)),
            distinct_trajectories=distinct_traces,panel_ids=panel_ids,distinct_inputs=len(set(panel_ids)),
            device="cuda",gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_reserved()))
        if u in (10,20,30):torch.save(net.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and dp>0 and change>0:break
        if pilot and u==end:raise ValueError("no demonstrated physical update in three packets")
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,update=u),out/"resume.pt")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=("A00","A01","A02","A03","A04P","A04T","A05"))
    tag=parser.parse_args().run;out=RUNS/tag;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    write(out/"inputs.json",dict(run=tag,time=time.time(),banks={k:v[1] for k,v in BANKS.items()},
        sha256={p.name:sha(p) for p in [*HERE.glob("*.py"),*(p for p,_ in WEIGHTS.values())]}))
    net=initial()
    if tag in ("A00","A01","A02","A03"):
        mode={"A00":"off","A01":"corridor","A02":"dense","A03":"both"}[tag]
        torch.save(net.state_dict(),out/"initial.pt");evaluate(net,mode,out,"initial")
    elif tag in ("A04P","A04T"):
        net.select.cuda();opt=torch.optim.Adam(net.select.parameters(),lr=.004);rng=np.random.default_rng(34001)
        if tag=="A04P":train(net,opt,rng,1,3,out,True)
        else:
            chk=torch.load(RUNS/"A04P/resume.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(chk["net"]);opt.load_state_dict(chk["opt"]);rng.bit_generator.state=chk["rng"]
            train(net,opt,rng,chk["update"]+1,30,out,False)
    else:
        best=None
        for u in (10,20,30):
            p=RUNS/"A04T"/f"rl-{u:02}.pt"
            net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
            score=evaluate(net,"both",out,f"rl-{u:02}")
            if best is None or score>best:
                best=score;(out/"frozen.pt").write_bytes(p.read_bytes())


if __name__=="__main__":main()

