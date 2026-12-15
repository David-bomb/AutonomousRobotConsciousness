"""Q00–Q04 physical comparisons of conditioned and uniform geodesic quantiles."""
import argparse
from collections import Counter
import json
import time
import numpy as np
import torch
from common import (BASE, DEV, HERE, PINS, ROOT, RUNS, TRAIN, append, bank, environment,
                  initial, records, sha, write, BlindView, MOVES, Status)
from maze.grid import wave
from policy_impl import Encoder


def episode(row,net,mode,rng=None,with_reward=False):
    env=environment(row)
    enc=Encoder(net,mode)
    device=next(net.select.parameters()).device
    seq,items=[],[]
    changed=0
    offered=0
    while env.status is Status.RUNNING:
        ctx,prior,actions=enc.encode(BlindView.observe(env.view))
        a=int(actions[0])
        if actions[1]!=a and prior[1]>-999:
            offered+=1
            args=[torch.as_tensor(v,device=device) for v in (ctx,prior,actions)]
            with torch.no_grad():
                logits=net(*args)
            if rng is None:
                a=int(logits.argmax())
            else:
                probs=(logits/.7).softmax(-1).cpu().numpy().astype(float)
                a=int(rng.choice(8,p=probs/probs.sum()))
                items.append((ctx,prior,actions,a))
        changed+=a!=actions[0]
        seq.append(str(a));env.step(MOVES[a])
    out=dict(name=row["name"],family=row["family"],status=env.status.name,
             success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(seq),changed=int(changed),
             different_offers=offered,retained_control=offered-int(changed))
    if with_reward:
        dist={p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}
        start=dist[env.level.start]
        out["reward"]=out["success"]+.1*float(np.clip((start-dist[env.position])/max(1,start),-1,1))-.001*min(env.steps,150)
    return out,items


def evaluate(net,mode,out,tag):
    data=[]
    for row in bank(DEV):
        record,_=episode(row,net,mode)
        append(out/f"{tag}.jsonl",record)
        data.append(record)
    reference={r["name"]:r for r in records(ROOT/"results/E-0021/conditional/runs/G05-u12-dev.jsonl")}
    changed=[r["name"] for r in data if any(r[k]!=reference[r["name"]][k] for k in ("moves","status"))]
    wins=[r for r in data if r["success"]]
    score=dict(tag=tag,score=len(wins),families=Counter(r["family"] for r in wins),
               reasons=Counter(r["status"] for r in data),changed=sum(r["changed"] for r in data),
               different_offers=sum(r["different_offers"] for r in data),
               steps=sum(r["steps"] for r in wins),differing_traces=len(changed),
               gains=[r["name"] for r in wins if reference[r["name"]]["status"]!="SUCCESS"],
               losses=[r["name"] for r in data if not r["success"] and reference[r["name"]]["status"]=="SUCCESS"])
    append(out/"scores.jsonl",score)
    if mode=="off" and changed:
        raise RuntimeError("initial G05 differs")
    return score


def train(net,opt,rng,start,end,out,pilot):
    split=json.loads((RUNS/"Q01d/split.json").read_text(encoding="utf-8"))
    excluded=set(split["tune"]) | set(split["held"])
    rows=[r for r in bank(TRAIN) if r["name"] not in excluded]
    if len(rows)!=2800:
        raise ValueError("unexpected whole-geometry split")
    groups={k:[r for r in rows if r["family"]==k] for k in sorted({r["family"] for r in rows})}
    for u in range(start,end+1):
        previous=[p.detach().clone() for p in net.select.parameters()]
        opt.zero_grad()
        panel=[];advantages=[]
        batch=[g[int(rng.integers(len(g)))] for g in groups.values()]
        for row in batch:
            base,_=episode(row,net,"off",with_reward=True)
            result,items=episode(row,net,"condition",rng,True)
            adv=result["reward"]-base["reward"];advantages.append(adv)
            append(out/"train.jsonl",dict(update=u,control=base,sampled=result,advantage=adv))
            if not items:
                continue
            ctx,prior,actions,chosen=zip(*items)
            args=[torch.as_tensor(np.stack(v),device="cuda") for v in (ctx,prior,actions)]
            logits=net(*args)
            picks=torch.tensor(chosen,device="cuda")[:,None]
            loss=-adv*(logits/.7).log_softmax(-1).gather(1,picks).sum()/len(batch)
            loss.backward()
            panel.append(([v[:12] for v in args],logits[:12].detach()))
        norm=float(torch.nn.utils.clip_grad_norm_(net.select.parameters(),1.))
        opt.step()
        with torch.no_grad():
            dw=max(float((p-q).abs().max()) for p,q in zip(net.select.parameters(),previous))
            after=[net(*args) for args,_ in panel]
            dp=max((float(((z/.7).softmax(-1)-(old/.7).softmax(-1)).abs().max())
                    for z,(_,old) in zip(after,panel)),default=0.)
            flips=sum(int((z.argmax(-1)!=old.argmax(-1)).sum()) for z,(_,old) in zip(after,panel))
        append(out/"updates.jsonl",dict(update=u,device="cuda",gpu=torch.cuda.get_device_name(),weights=dw,
               physical_probabilities=dp,flips=flips,advantages=advantages,norm=norm,peak=torch.cuda.max_memory_reserved()))
        if u in (10,25,40):torch.save(net.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and dp>0 and dw>0:break
        if pilot and u==end:raise RuntimeError("no demonstrated physical update in five batches")
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,update=u),out/"resume.pt")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("Q00","Q02u","Q02c","Q03p","Q03t","Q04"))
    tag=parser.parse_args().tag
    out=RUNS/tag
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(46003)
    net=initial()
    inputs=dict(tag=tag,time=time.time(),seed=46003,base=PINS[BASE],train=PINS[TRAIN],
                dev=PINS[DEV],code={p.name:sha(p) for p in HERE.glob("*.py")})
    if tag!="Q00":
        path=RUNS/"Q01t/frozen.pt"
        net.quantiles.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        inputs["quantiles"]=sha(path)
    write(out/"inputs.json",inputs)
    modes={"Q00":"off","Q02u":"uniform","Q02c":"condition"}
    if tag in modes:
        torch.save(net.state_dict(),out/"initial.pt")
        evaluate(net,modes[tag],out,"initial")
    elif tag in ("Q03p","Q03t"):
        net.select.cuda()
        opt=torch.optim.Adam(net.select.parameters(),lr=.004)
        rng=np.random.default_rng(46003)
        start=1
        if tag=="Q03t":
            chk=torch.load(RUNS/"Q03p/resume.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(chk["net"])
            opt.load_state_dict(chk["opt"])
            rng.bit_generator.state=chk["rng"]
            start=chk["update"]+1
        train(net,opt,rng,start,5 if tag=="Q03p" else 40,out,tag=="Q03p")
    else:
        best=None
        for u in (10,25,40):
            path=RUNS/"Q03t"/f"rl-{u:02}.pt"
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            score=evaluate(net,"condition",out,f"rl-{u:02}")
            order=(score["score"],-score["steps"])
            if best is None or order>best:
                best=order
                (out/"frozen.pt").write_bytes(path.read_bytes())
                write(out/"selection.json",dict(update=u,score=score["score"],steps=score["steps"],weights=sha(path)))


if __name__=="__main__":
    main()


