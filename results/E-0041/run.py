"""Y00/Y03–Y05 native comparisons with training-only latent labels kept offline."""
import argparse
from collections import Counter
import json
import time
import numpy as np
import torch
from data import (BASE, DEV, HERE, PINS, ROOT, RUNS, TRAIN, append, bank, environment,
                  initial, records, sha, write, BlindView, MOVES, Status)
from maze.grid import wave
from policy_impl import Encoder


def episode(row,net,mode,rng=None,with_reward=False):
    env=environment(row)
    enc=Encoder(net,mode)
    device=next(net.select.parameters()).device
    seq,items=[],[]
    changed=0
    while env.status is Status.RUNNING:
        ctx,prior,actions=enc.encode(BlindView.observe(env.view))
        a=int(actions[0])
        if actions[1]!=a and prior[1]>-999:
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
             success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(seq),changed=int(changed))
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
               steps=sum(r["steps"] for r in wins),differing_traces=len(changed),
               gains=[r["name"] for r in wins if reference[r["name"]]["status"]!="SUCCESS"],
               losses=[r["name"] for r in data if not r["success"] and reference[r["name"]]["status"]=="SUCCESS"])
    append(out/"scores.jsonl",score)
    if mode=="off" and changed:
        raise RuntimeError("initial G05 differs")
    return score


def train(net,opt,rng,start,end,out,pilot):
    split=json.loads((RUNS/"Y-SPLIT0/split.json").read_text(encoding="utf-8"))
    fit=set(split["fit"])
    rows=[r for r in bank(TRAIN) if r["name"] in fit]
    if len(rows)!=6800:
        raise ValueError("unexpected whole-geometry split")
    groups={k:[r for r in rows if r["family"]==k] for k in sorted({r["family"] for r in rows})}
    for u in range(start,end+1):
        previous=[p.detach().clone() for p in net.select.parameters()]
        opt.zero_grad()
        panel=[];advantages=[]
        batch=[g[int(rng.integers(len(g)))] for g in groups.values()]
        for row in batch:
            base,_=episode(row,net,"off",with_reward=True)
            result,items=episode(row,net,"rank",rng,True)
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
    parser.add_argument("tag",choices=("Y00","Y03","Y04P","Y04T","Y05"))
    tag=parser.parse_args().tag
    out=RUNS/tag
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(41004)
    net=initial()
    write(out/"inputs.json",dict(tag=tag,time=time.time(),seed=41004,base=PINS[BASE],
          train=PINS[TRAIN],dev=PINS[DEV],code={p.name:sha(p) for p in HERE.glob("*.py")}))
    if tag=="Y00":
        torch.save(net.state_dict(),out/"initial.pt")
        evaluate(net,"off",out,"initial")
    elif tag=="Y03":
        path=RUNS/"Y02T/frozen.pt"
        net.ranker.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        best=None
        for threshold in (.4,1.2,2.):
            net.threshold.fill_(threshold)
            result=evaluate(net,"rank",out,f"margin-{threshold:.1f}")
            order=(result["score"],-result["changed"],threshold)
            if best is None or order>best:
                best=order
                torch.save(net.state_dict(),out/"frozen.pt")
                write(out/"selection.json",dict(threshold=threshold,score=result["score"],teacher=sha(path)))
    elif tag in ("Y04P","Y04T"):
        net.load_state_dict(torch.load(RUNS/"Y03/frozen.pt",weights_only=True,map_location="cpu"))
        net.select.cuda()
        opt=torch.optim.Adam(net.select.parameters(),lr=.004);rng=np.random.default_rng(41004)
        start=1
        if tag=="Y04T":
            chk=torch.load(RUNS/"Y04P/resume.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(chk["net"]);opt.load_state_dict(chk["opt"])
            rng.bit_generator.state=chk["rng"];start=chk["update"]+1
        train(net,opt,rng,start,5 if tag=="Y04P" else 40,out,tag=="Y04P")
    else:
        best=None
        for u in (10,25,40):
            path=RUNS/"Y04T"/f"rl-{u:02}.pt"
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            sc=evaluate(net,"rank",out,f"rl-{u:02}")
            order=(sc["score"],-sc["steps"])
            if best is None or order>best:
                best=order
                (out/"frozen.pt").write_bytes(path.read_bytes())


if __name__=="__main__":
    main()
