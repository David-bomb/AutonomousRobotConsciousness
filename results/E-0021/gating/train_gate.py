"""T00-only family fitting and native episode reward training of the selector."""
from collections import defaultdict
import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

from e0021_gating_runtime import HERE,ROOT,J01T,FAMILIES,MOVES,BlindView,bank,environment,evaluate,gpu,restore,sha,trip,write
from policy_impl import geometry_features


def collect(out):
    by_name={r["name"]:r for r in bank("train")}
    folder=ROOT/"results/E-0020/vision/runs/J01t"
    paths=[folder/f"shard-{i:03}.json" for i in range(50)]
    if hashlib.sha256(b"".join(bytes.fromhex(sha(p)) for p in paths)).hexdigest()!=J01T:
        raise ValueError("J01t digest mismatch")
    names=set()
    xs,ys,weights,held=[],[],[],[]
    for block,path in enumerate(paths):
        for log in json.loads(path.read_text(encoding="utf-8")):
            name=log["name"]
            if name in names:
                raise ValueError("repeated map across J01t trajectories")
            names.add(name)
            row=by_name[name]
            env=environment(row)
            snapshots=set()
            samples=[]
            for step,ch in enumerate(log["moves"]):
                if step in (0,1,2) or (step<=160 and step%4==0):
                    view=BlindView.observe(env.view)
                    if view.memory not in snapshots:
                        snapshots.add(view.memory)
                        px,py=view.position
                        goal=(py+view.dy)*len(view.memory[0])+px+view.dx
                        samples.append(geometry_features(view.memory,goal))
                env.step(MOVES[int(ch)])
            if env.status.name!=log["status"] or env.steps!=log["steps"] or not samples:
                raise ValueError(f"T00 replay mismatch for {name}")
            val=block%10==9
            xs.extend(samples)
            ys.extend([FAMILIES.index(row["family"])]*len(samples))
            weights.extend([1./len(samples)]*len(samples))
            held.extend([val]*len(samples))
            write(out,"source.jsonl",dict(name=name,shard=block,held=val,states=len(samples),
                                          family=row["family"],steps=env.steps,status=env.status.name))
        if block%10==9:
            print("J01t",block+1,len(names),len(xs),flush=True)
    assert len(names)==1000
    data=[np.asarray(z) for z in (xs,ys,weights,held)]
    np.savez_compressed(out/"geometry-features.npz",x=data[0],y=data[1],weight=data[2],held=data[3])
    return data


def fit_family(out):
    raw_x,raw_y,raw_weight,held=collect(out)
    net=restore(HERE/"runs/H10/initial.pt").cuda()
    torch.manual_seed(21412)
    rng=np.random.default_rng(21412)
    x=torch.from_numpy(raw_x).cuda()
    y=torch.from_numpy(raw_y).long().cuda()
    w=torch.from_numpy(raw_weight.astype(np.float32)).cuda()
    train=np.flatnonzero(~held)
    val=torch.from_numpy(np.flatnonzero(held)).cuda()
    train_t=torch.from_numpy(train).cuda()
    wfit=w[train_t]
    mean=(x[train_t]*wfit[:,None]).sum(0)/wfit.sum()
    sd=((x[train_t]-mean).square()*wfit[:,None]).sum(0)/wfit.sum()
    net.center.copy_(mean)
    net.scale.copy_(sd.sqrt().clamp_min(.025))
    normalized=w/wfit.mean()
    optimizer=torch.optim.AdamW(net.family.parameters(),lr=.001,weight_decay=.0001)
    net.family.train()
    for epoch in range(1,25):
        ids=rng.permutation(train)
        running=0.
        for first in range(0,len(ids),256):
            batch=torch.from_numpy(ids[first:first+256]).cuda()
            logits=net.family_logits(x[batch])
            loss=(F.cross_entropy(logits,y[batch],reduction="none")*normalized[batch]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running+=float(loss.detach())*len(batch)
        write(out,"epochs.jsonl",dict(epoch=epoch,loss=running/len(ids),states=len(ids),**gpu()))
    net.eval()
    with torch.inference_mode():
        logits=net.family_logits(x[val])
        calibration={}
        for temp in (.7,1.,1.3,1.6):
            ce=F.cross_entropy(logits/temp,y[val],reduction="none")
            calibration[temp]=float((ce*w[val]).sum()/w[val].sum())
        chosen=min(calibration,key=calibration.get)
        cal=(logits/chosen).softmax(-1)
        acc=float(((cal.argmax(-1)==y[val]).float()*w[val]).sum()/w[val].sum())
        net.temperature.fill_(chosen)
    write(out,"calibration.jsonl",dict(grid=calibration,chosen=chosen,map_weighted_accuracy=acc,
                                      held_states=len(val),train_states=len(train)))
    net.cpu()
    best=None
    for tau in (.7,.9):
        net.threshold.fill_(tau)
        path=out/f"tau-{int(tau*100)}.pt"
        torch.save(net.state_dict(),path)
        score=evaluate(out,f"tau-{int(tau*100)}",restore(path))
        rank=(score["success"],-score["fp_cases"],tau)
        if best is None or rank>best:
            best=rank
            (out/"teacher.pt").write_bytes(path.read_bytes())
            (out/"selected.json").write_text(json.dumps(dict(threshold=tau,temperature=chosen,
                weights=sha(path),rank=rank)),encoding="utf-8")


def fit_rl(out):
    source=HERE/"runs/H11-r1/teacher.pt"
    net=restore(source)
    net.select.cuda()
    optimizer=torch.optim.Adam(net.select.parameters(),lr=.012)
    rng=np.random.default_rng(21413)
    torch.manual_seed(21413)
    groups=defaultdict(list)
    for row in bank("train"):
        groups[row["family"]].append(row)
    other=sorted(set(groups)-{"baffles"})
    panel=[]
    best=None
    for step in range(1,13):
        before=[p.detach().clone() for p in net.select.parameters()]
        optimizer.zero_grad(set_to_none=True)
        families=["baffles"]*8+rng.choice(other,4,replace=False).tolist()
        nchoices=0
        for fam in families:
            records=groups[fam]
            row=records[int(rng.integers(len(records)))]
            result,choices=trip(row,net,rng=rng)
            write(out,"train.jsonl",dict(update=step,reward=result["success"],disputes=len(choices),**result))
            nchoices+=len(choices)
            if step==1 and choices:
                panel.extend(v[0] for v in choices[::max(1,len(choices)//24)][:24])
            for i in range(0,len(choices),256):
                feat,a=zip(*choices[i:i+256])
                inp=torch.from_numpy(np.stack(feat)).cuda()
                actions=torch.tensor(a,dtype=torch.float32,device="cuda")
                binary_logits=net.select(inp).squeeze(-1)/.8
                neglog=F.binary_cross_entropy_with_logits(binary_logits,actions,reduction="sum")
                ((result["success"]-.5)*neglog/len(families)).backward()
        if not panel:
            raise RuntimeError("no disputed action in the first RL block")
        fixed=torch.from_numpy(np.stack(panel)).cuda()
        old=net.select(fixed).detach()
        grad=float(torch.nn.utils.clip_grad_norm_(net.select.parameters(),2.))
        optimizer.step()
        with torch.no_grad():
            new=net.select(fixed)
            delta=float((new-old).abs().max())
            flips=int(((new>0)!=(old>0)).sum())
            change=max(float((p-q).abs().max()) for p,q in zip(net.select.parameters(),before))
        write(out,"updates.jsonl",dict(update=step,disputes=nchoices,grad=grad,weights=change,
                                      logits=delta,changed_commands=flips,panel=len(panel),**gpu()))
        print("RL",step,nchoices,delta,flips,flush=True)
        if step==1 and (grad<=0 or change<=0 or delta<=0):
            raise RuntimeError("no demonstrated reward-dependent CUDA parameter/logit change")
        if step in (4,8,12):
            path=out/f"rl-{step:02}.pt"
            torch.save(net.state_dict(),path)
            score=evaluate(out,f"rl-{step:02}",restore(path))
            if best is None or score["success"]>best:
                best=score["success"]
                (out/"frozen.pt").write_bytes(path.read_bytes())
                (out/"selected.json").write_text(json.dumps(dict(update=step,success=best,start=sha(source),
                                                               weights=sha(path))),encoding="utf-8")

