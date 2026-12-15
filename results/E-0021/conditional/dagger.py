"""G04/G05. Разметка реально поставленных запросов в состояниях агента."""
import argparse
from functools import lru_cache
import json
import shutil
import sys
import time
import traceback
import numpy as np
import torch
from run import (HERE,OUT,Environment,Status,BlindView,MOVES,OFFSETS,Policy,append,bank,evaluate,
                 load,outcome,save,sha,wave,weights)
sys.path.insert(0,str(HERE/"guarded"))
from guarded.policy_impl import GuardedPolicy


def collect():
    rng=np.random.default_rng(21104)
    cases=bank("train")
    used={json.loads(s)["name"] for name in ("G01d-trips.jsonl","G02-train.jsonl")
          for s in (OUT/name).read_text().splitlines()}
    names=[k for k in cases if k not in used]
    chosen=rng.permutation(len(names))[:320]
    model=load("frozen.pt")
    features,bases,labels=[],[],[]
    for num,id_ in enumerate(chosen,1):
        fam,lvl=cases[names[id_]]
        env=Environment(lvl)
        actor=Policy(model)
        gated=GuardedPolicy(model)
        width=len(lvl.grid[0])
        seen=set()
        seq,targets,interventions,requests=[],[],[],[]

        @lru_cache(maxsize=None)
        def exact(target):
            arr=np.full(width*len(lvl.grid),10000,np.int32)
            for (px,py),d,_ in wave(lvl.grid,[(int(target%width),int(target//width))]):
                arr[py*width+px]=d
            return arr

        @lru_cache(maxsize=256)
        def choose(view):
            x,b,_,target=actor.inputs(view)
            pos=view.position[1]*width+view.position[0]
            valid=b>-999.
            dest=np.where(valid,pos+OFFSETS[:,1]*width+OFFSETS[:,0],pos)
            arr=exact(target)
            y=valid & (arr[dest]==arr[pos]-1)
            assert y.any()
            with torch.no_grad():
                a=int(model(torch.from_numpy(x),torch.from_numpy(b)).argmax())
            return a,target,y

        while env.status is Status.RUNNING:
            view=BlindView.observe(env.view)
            a,target,y=choose(view)
            if env.steps%2==0 and env.steps<240 and view not in seen:
                seen.add(view)
                x,b,_,check=gated.inputs(view)
                assert check==target
                features.append(x.astype(np.float16))
                bases.append(b)
                labels.append(y)
                requests.append(dict(step=env.steps,target=target,optimal=np.flatnonzero(y).tolist(),
                                     original_action=a,offset=len(labels)-1))
            mixed=num%2==0 and rng.random()<.25
            if mixed:
                a=int(rng.choice(np.flatnonzero(y)))
            interventions.append(int(mixed))
            seq.append(a)
            targets.append(target)
            env.step(MOVES[a])
        append(OUT/"G04d-trips.jsonl",dict(**outcome(env,fam,seq),targets=targets,
               interventions="".join(map(str,interventions)),queries=requests))
        if num%40==0:
            print("G04d",num,len(labels),flush=True)
    np.savez_compressed(OUT/"G04d-labels.npz",x=np.stack(features),p=np.stack(bases),y=np.stack(labels))


def tune():
    torch.manual_seed(21105)
    rng=np.random.default_rng(21105)
    with np.load(OUT/"G04d-labels.npz") as data:
        x,p,y=(data[k] for k in ("x","p","y"))
    valid=np.any(y&(p>-999.),axis=1)
    save(OUT/"G04s-counts.json",dict(new_total=len(y),usable=int(valid.sum()),
                                     excluded=int((~valid).sum())))
    new=(x[valid],p[valid],y[valid])
    old=[[],[],[]]
    for i in range(50):
        if i%10!=9:
            with np.load(OUT/f"labels-{i:03}.npz") as data:
                for rows,k in zip(old,("x","p","y")):
                    rows.append(data[k])
    old=tuple(np.concatenate(rows) for rows in old)
    dev=bank("dev")
    model=load("frozen.pt","cuda")
    opt=torch.optim.AdamW(model.turn.parameters(),lr=.0004,weight_decay=.0001)
    best=-1
    for step in range(1,201):
        losses=[]
        for group,soft in ((new,False),(old,True)):
            ids=rng.integers(len(group[0]),size=128)
            xx,pp,yy=[torch.as_tensor(z[ids],device="cuda",dtype=torch.float32) for z in group]
            lp=model(xx,pp).log_softmax(-1)
            if soft:
                losses.append(-(lp*yy).sum(-1).div(yy.sum(-1)).mean())
            else:
                losses.append(-lp.masked_fill(yy==0,-float("inf")).logsumexp(-1).mean())
        loss=(losses[0]+losses[1])*.5
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        append(OUT/"G04s-loss.jsonl",dict(step=step,new=losses[0].item(),old=losses[1].item()))
        if step in (100,200):
            tag=f"G04s-u{step}"
            weights(model,tag+".pt")
            score=evaluate(dev,load(tag+".pt"),tag,policy_factory=GuardedPolicy)
            if score>best:
                best=score
                shutil.copyfile(OUT/(tag+".pt"),OUT/"dagger-supervised.pt")
                save(OUT/"G04s-selected.json",dict(tag=tag,step=step,score=score,
                                                   sha256=sha(OUT/"dagger-supervised.pt")))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=("G04d","G04a","G04s","G05"))
    tag=parser.parse_args().run
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    g02=json.loads((OUT/"G02-selected.json").read_text())
    if sha(OUT/"frozen.pt")!=g02["sha256"]:
        raise ValueError("G02 selected weights changed")
    if g02["score"]>=63:
        raise ValueError("G04 preregistered condition failed")
    with (OUT/(tag+"-started.json")).open("x",encoding="utf-8") as file:
        json.dump(dict(start=time.time(),source_weight=sha(OUT/"frozen.pt"),
            code={str(p.relative_to(HERE)):sha(p) for p in [*HERE.glob("*.py"),*(HERE/"guarded").glob("*.py")]}),file)
    try:
        if tag in {"G04s","G05"}:
            gpu=torch.cuda.get_device_properties(0)
            torch.cuda.set_per_process_memory_fraction(min(1.,1024**3/gpu.total_memory))
        if tag=="G04d":
            collect()
        elif tag=="G04a":
            evaluate(bank("dev"),load("frozen.pt"),tag,policy_factory=GuardedPolicy)
        elif tag=="G04s":
            tune()
        else:
            from fit import reinforce
            reinforce(prefix="G05",seed=21106,start="dagger-supervised.pt",
                      selected="dagger-frozen.pt",rounds=12,dev_steps=(4,8,12),policy_factory=GuardedPolicy)
        save(OUT/(tag+"-complete.json"),dict(end=time.time()))
    except BaseException:
        save(OUT/(tag+"-failed.json"),dict(end=time.time(),error=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
