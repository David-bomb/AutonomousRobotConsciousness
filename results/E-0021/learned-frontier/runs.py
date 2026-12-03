"""Registered L00/L03/L04/L05 rollouts, restricted to T00 and E-0018 dev."""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
import traceback
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from policy_impl import Actor,Distance,Encoder,Frozen,HERE,MOVES,ROOT

FRONT=HERE.parent/"frontier"
spec=importlib.util.spec_from_file_location("e21_l_ppo",FRONT/"pilot.py")
ppo=importlib.util.module_from_spec(spec);spec.loader.exec_module(ppo)
shared=ppo.shared
RUN=HERE/"runs"
T00=ROOT/"results/E-0020/train-extra/train.jsonl"
BANK_SHA="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
SEED=211704


def dump_policy(path,actor,geo):
    torch.save(dict(actor={k:v.cpu() for k,v in actor.state_dict().items()},distance=geo.state_dict()),path)


def episode(case,actor,geo):
    family,level=case;env=shared.Environment(level);policy=Frozen(actor,geo)
    cmds,events=[],[];visited={env.position}
    repeat=stalls=fresh=missing=0
    while env.status is shared.Status.RUNNING:
        m=env.view.memory
        move,h0,h1,n=policy.inspect(shared.BlindView.observe(env.view))
        cmds.append(MOVES.index(move));shared.step_record(env,move,events)
        missing+=n==0
        if m!=env.view.memory:fresh+=1;visited={env.position}
        else:
            repeat+=env.position in visited;visited.add(env.position);stalls+=h1>=h0-1e-5
    return dict(**shared.row_for(family,env,cmds,events),growth_steps=fresh,stale_revisits=repeat,
                nondescending_stable=stalls,no_terminal_steps=missing)


def dev(out,tag,actor,geo):
    rows=[];cases=shared.bank("dev")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(lambda c:episode(c,actor,geo),cases):
            shared.append(out/(tag+".jsonl"),row);rows.append(row)
    result=dict(success=sum(r["success"] for r in rows),n=len(rows),status=dict(Counter(r["status"] for r in rows)),
                families={f:sum(r["success"] for r in rows if r["family"]==f) for f,_ in cases},
                stale_revisits=sum(r["stale_revisits"] for r in rows),nondescending=sum(r["nondescending_stable"] for r in rows),
                no_terminal_steps=sum(r["no_terminal_steps"] for r in rows))
    print(tag,result,flush=True)
    return result


def t00():
    if shared.digest(T00)!=BANK_SHA:raise RuntimeError("T00 hash")
    return [json.loads(s) for s in T00.read_text().splitlines()]


def geonet():
    s=json.loads((RUN/"E21-L02T/summary.json").read_text())
    geo=Distance()
    p=RUN/"E21-L02T"/f"e{s['selected']}.pt"
    if shared.digest(p)!=s["weights_sha"]:raise ValueError("Selected teacher changed")
    geo.load_state_dict(torch.load(p,weights_only=True))
    return geo.eval()


def train(out,stage):
    from maze.levels import Level
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    weights=torch.load(RUN/"E21-L03/model.pt",weights_only=True)
    geo=Distance();geo.load_state_dict(weights["distance"]);geo.eval()
    actor=Actor().cuda();actor.load_state_dict(weights["actor"])
    # The shared collector has a single pure feature function. Bind the fixed CPU teacher
    # only in this training process; the public frozen policy carries its own encoder.
    shared.features=Encoder(geo)
    opt=torch.optim.Adam(actor.parameters(),lr=.003);rng=np.random.default_rng(SEED)
    split=json.loads((RUN/"E21-L01/split.json").read_text());exclude=set(split["hold"])
    groups=defaultdict(list)
    for r in t00():
        if r["name"] not in exclude:groups[r["family"]].append(r)
    if stage=="first":updates=range(1,2)
    else:
        s=torch.load(out/"first.pt",weights_only=True)
        actor.load_state_dict(s["net"]);opt.load_state_dict(s["opt"]);rng.bit_generator.state=s["maps"]
        torch.cuda.set_rng_state(s["cuda"]);updates=range(2,17)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for u in updates:
            sample=[group[i] for _,group in sorted(groups.items()) for i in rng.choice(len(group),2,replace=False)]
            cases=[(r["family"],Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))) for r in sample]
            start=time.monotonic();torch.cuda.reset_peak_memory_stats()
            data=shared.episode_batch(cases,actor,pool,int(rng.integers(2**32)),out/"train.jsonl",u)
            report=ppo.update(actor,opt,data);report.update(update=u,seconds=time.monotonic()-start)
            shared.append(out/"updates.jsonl",report);print(report,flush=True)
            if not (report["parameter_delta_l2"]>0 and report["logit_delta_max"]>0) or report["peak_reserved"]>.5*1024**3:
                raise RuntimeError("Physical policy update or memory threshold")
            if u==1:
                torch.save(dict(net=actor.state_dict(),opt=opt.state_dict(),maps=rng.bit_generator.state,
                                cuda=torch.cuda.get_rng_state()),out/"first.pt")
            if u in (8,16):dump_policy(out/f"u{u}.pt",actor,geo)


def entry(phase,stage):
    out=RUN/phase;cont=phase=="E21-L04" and stage=="remaining"
    out.mkdir(parents=True,exist_ok=cont)
    if cont:(out/"continued.txt").open("x").close()
    files=[HERE/p for p in ("learned.cpp","learned.dll","policy_impl.py","runs.py","protocol.md")]
    files+=[FRONT/"pilot.py",FRONT/"frontier.cpp",ROOT/"results/E-0020/spatial/pilot.py",ROOT/"results/E-0020/spatial/spatial.cpp",shared.E18/"policy.py"]
    files+=[ROOT/"maze"/(p+".py") for p in ("environment","memory","levels","grid","interface")]
    m=dict(code={p.relative_to(ROOT).as_posix():shared.digest(p) for p in files},T00=BANK_SHA,dev=shared.HASH["dev"],
           python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__)
    if cont:assert m==json.loads((out/"input.json").read_text())
    else:shared.save(out/"input.json",m)
    torch.set_num_threads(1);torch.manual_seed(SEED if phase=="E21-L04" else 211703)
    try:
        if phase in ("E21-L00","E21-L03"):
            actor=Actor();geo=geonet() if phase=="E21-L03" else Distance().eval()
            dump_policy(out/"model.pt",actor,geo)
            res=dev(out,"dev",actor,geo)
        elif phase=="E21-L04":
            train(out,stage)
            if stage=="first":return
            res=dict(updates=16)
        else:
            res={}
            for u in (8,16):
                s=torch.load(RUN/"E21-L04"/f"u{u}.pt",weights_only=True)
                actor=Actor();actor.load_state_dict(s["actor"])
                geo=Distance();geo.load_state_dict(s["distance"])
                res[u]=dev(out,f"u{u}",actor,geo)
            res=dict(selected=max(res,key=lambda k:res[k]["success"]),results=res)
        shared.save(out/"summary.json",res)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=["E21-L00","E21-L03","E21-L04","E21-L05"]);cli.add_argument("--stage",choices=["first","remaining"])
    a=cli.parse_args()
    if (a.phase=="E21-L04")!=(a.stage is not None):cli.error("--stage is required for L04 only")
    entry(a.phase,a.stage)
