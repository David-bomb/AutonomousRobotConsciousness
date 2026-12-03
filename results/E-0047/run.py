"""Registered train/dev evaluation of the same two spatial heads and a physical residual."""
import argparse
from collections import Counter
import json
import numpy as np
import torch
from common import BASE,DEV,HERE,PINS,ROOT,RUNS,TRAIN,BlindView,MOVES,Status,append,bank,environment,initial,records,sha,write
from maze.grid import wave
from policy_impl import Encoder,MODES


def episode(row,net,mode,guard_mass=.30,rng=None,reward=False):
    env=environment(row);enc=Encoder(net,mode,guard_mass)
    device=next(net.select.parameters()).device
    seq=[];items=[]
    while env.status is Status.RUNNING:
        ctx,prior,legal=enc.encode(BlindView.observe(env.view))
        with torch.no_grad():
            args=[torch.as_tensor(z,device=device) for z in (ctx,prior,legal)]
            logits=net(*args)
            if rng is None:a=int(logits.argmax())
            else:
                probs=(logits/.7).softmax(-1).cpu().numpy().astype(float)
                a=int(rng.choice(8,p=probs/probs.sum()))
                if legal.sum()>1:items.append((ctx,prior,legal,a))
        seq.append(str(a));env.step(MOVES[a])
    r=dict(name=row["name"],family=row["family"],status=env.status.name,
           success=int(env.status is Status.SUCCESS),steps=env.steps,refuels=env.refuels,repairs=env.repairs,moves="".join(seq))
    if reward:
        dist={p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}
        start=dist[env.level.start]
        r["reward"]=r["success"]+.10*float(np.clip((start-dist[env.position])/max(1,start),-1,1))-.001*min(env.steps,150)
    return r,items


def evaluate(net,mode,out,tag,mass=.30):
    ref={r["name"]:r for r in records(ROOT/"results/E-0021/conditional/runs/G05-u12-dev.jsonl")}
    terms=("status","steps","moves","refuels","repairs")
    rows=[]
    for row in bank(DEV):
        record,_=episode(row,net,mode,mass)
        append(out/f"{tag}.jsonl",record);rows.append(record)
    wins=[r for r in rows if r["success"]]
    changed=[r["name"] for r in rows if any(r[k]!=ref[r["name"]][k] for k in terms)]
    s=dict(tag=tag,mode=mode,score=len(wins),steps=sum(r["steps"] for r in wins),traces_changed=len(changed),
           families=Counter(r["family"] for r in wins),stops=Counter(r["status"] for r in rows),
           gains=[r["name"] for r in wins if not ref[r["name"]]["success"]],
           losses=[r["name"] for r in rows if not r["success"] and ref[r["name"]]["success"]])
    append(out/"scores.jsonl",s)
    if mode=="off" and (changed or len(rows)!=100):raise ValueError("G05 baseline mismatch")
    return s


def learn(net,opt,rng,start,end,out,pilot):
    split=json.loads((RUNS/"J01/split.json").read_text(encoding="utf-8"))
    rows=[r for r in bank(TRAIN) if split[r["name"]]=="fit"]
    groups={f:[r for r in rows if r["family"]==f] for f in sorted({r["family"] for r in rows})}
    if len(rows)!=7200 or len(groups)!=10:raise ValueError("wrong training split")
    mode=MODES[int(net.mode)]
    fixed=initial()
    fixed.load_state_dict(torch.load(RUNS/"J03/frozen.pt",weights_only=True,map_location="cpu"))
    for update in range(start,end+1):
        prev=[p.detach().clone() for p in net.select.parameters()];panels=[];advantages=[]
        batch=[group[rng.integers(len(group))] for group in groups.values()]
        opt.zero_grad()
        for r in batch:
            baseline,_=episode(r,fixed,mode,reward=True)
            sampled,items=episode(r,net,mode,rng=rng,reward=True)
            adv=sampled["reward"]-baseline["reward"];advantages.append(adv)
            append(out/"train.jsonl",dict(update=update,baseline=baseline,sampled=sampled,advantage=adv))
            if not items:continue
            ctx,prior,legal,actions=zip(*items)
            args=[torch.as_tensor(np.stack(k),device="cuda") for k in (ctx,prior,legal)]
            chosen=torch.tensor(actions,device="cuda")[:,None]
            logits=net(*args)
            loss=-adv*(logits/.7).log_softmax(-1).gather(1,chosen).sum()/len(batch)
            loss.backward()
            panels.append(([k[:16] for k in args],logits[:16].detach()))
        grad=float(torch.nn.utils.clip_grad_norm_(net.select.parameters(),1.));opt.step()
        with torch.no_grad():
            dw=max(float((p-q).abs().max()) for p,q in zip(net.select.parameters(),prev))
            updated=[net(*args) for args,_ in panels]
            dp=max((float(((z/.7).softmax(-1)-(old/.7).softmax(-1)).abs().max()) for z,(_,old) in zip(updated,panels)),default=0.)
            flips=sum(int((z.argmax(-1)!=old.argmax(-1)).sum()) for z,(_,old) in zip(updated,panels))
        append(out/"updates.jsonl",dict(update=update,device="cuda",gpu=torch.cuda.get_device_name(),gradient=grad,
               weights=dw,physical_probabilities=dp,flips=flips,advantages=advantages,peak=torch.cuda.max_memory_reserved()))
        if update in (12,24,48):torch.save(net.state_dict(),out/f"rl-{update:02}.pt")
        if pilot and dp>0 and dw>0:break
        if pilot and update==end:raise ValueError("pilot failed to alter physical probabilities")
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,update=update),out/"resume.pt")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("J00","J00r","J03","J04p","J04t","J05"))
    tag=parser.parse_args().tag
    out=RUNS/tag;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(47002)
    net=initial()
    write(out/"inputs.json",dict(tag=tag,train=PINS[TRAIN],dev=PINS[DEV],base=PINS[BASE],
          code={p.name:sha(p) for p in HERE.glob("*.py")}))
    if tag=="J00":
        torch.save(net.state_dict(),out/"initial.pt");evaluate(net,"off",out,"g05")
    elif tag=="J00r":
        for mode in MODES:evaluate(net,mode,out,mode)
    elif tag=="J03":
        net.spatial.load_state_dict(torch.load(RUNS/"J02t/frozen.pt",map_location="cpu",weights_only=True))
        best=None
        for i,mode in enumerate(MODES):
            sc=evaluate(net,mode,out,mode)
            order=(sc["score"],-sc["steps"])
            if best is None or order>best:
                best=order;net.mode.fill_(i)
                torch.save(net.state_dict(),out/"frozen.pt")
                write(out/"selection.json",dict(mode=mode,score=sc["score"],steps=sc["steps"]))
        evaluate(net,MODES[int(net.mode)],out,"no-guard",0.)
    elif tag in ("J04p","J04t"):
        net.load_state_dict(torch.load(RUNS/"J03/frozen.pt",map_location="cpu",weights_only=True))
        net.select.cuda();opt=torch.optim.Adam(net.select.parameters(),lr=.003);rng=np.random.default_rng(47004);start=1
        if tag=="J04t":
            chk=torch.load(RUNS/"J04p/resume.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(chk["net"]);opt.load_state_dict(chk["opt"])
            rng.bit_generator.state=chk["rng"];start=chk["update"]+1
        learn(net,opt,rng,start,5 if tag=="J04p" else 48,out,tag=="J04p")
    else:
        best=None
        for u in (12,24,48):
            path=RUNS/"J04t"/f"rl-{u:02}.pt";net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            s=evaluate(net,MODES[int(net.mode)],out,f"rl-{u:02}")
            order=(s["score"],-s["steps"])
            if best is None or order>best:
                best=order;(out/"frozen.pt").write_bytes(path.read_bytes())
                write(out/"selection.json",dict(update=u,score=s["score"],steps=s["steps"],weights=sha(path)))


if __name__=="__main__":
    main()
