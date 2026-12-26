import argparse
from collections import Counter
import json
from time import perf_counter
from common89 import BANK, DEV, RUN, admitted, append, env, output, read, save, sha, split
from collect89 import build
from maze.environment import Status
from policy import MOVES, BlindView
from roads89 import Actor
import numpy as np
import torch


def release(mode):
    model = build()
    if mode:
        folder = RUN/f"LR02t-{mode}"
        path = folder/"selected.pt"
        meta = json.loads((folder/"selection.json").read_bytes())
        if sha(path)!=meta["sha"]:
            raise ValueError("prepared route weights changed")
        model.costs.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return model


def ride(model,row,rng=None):
    actor = Actor(model)
    scene = env(row)
    moves,decisions = [],[]
    changed = 0
    with torch.no_grad():
        while scene.status is Status.RUNNING:
            x,p = actor.inputs(BlindView.observe(scene.view))
            tx,tp = (torch.from_numpy(a).to(next(model.physical.parameters()).device) for a in (x,p))
            scores = model(tx,tp)
            if rng is None or np.count_nonzero(p)==1:
                a = int(scores.argmax())
            else:
                prob = scores.softmax(-1).cpu().numpy().astype(float)
                a = int(rng.choice(8,p=prob/prob.sum()))
                decisions.append((x,p,a))
            changed += int(a!=int(x[:,11].argmax()))
            moves.append(str(a))
            scene.step(MOVES[a])
    actor.inputs.cache_clear()
    actor.encoder.encode.cache_clear()
    actor.encoder.service.encode.cache_clear()
    actor.encoder.service.old.guard.inputs.cache_clear()
    success = int(scene.status is Status.SUCCESS)
    return dict(name=row["name"],family=row["family"],success=success,status=scene.status.name,
                moves="".join(moves),steps=scene.steps,refuels=scene.refuels,repairs=scene.repairs,
                changed=changed,reward=success-.0005*min(200,scene.steps)),decisions


def evaluate(model,out,tag):
    success,steps = 0,0
    families,stops = Counter(),Counter()
    for row in read(admitted(DEV)):
        e,_ = ride(model,row)
        append(out/(tag+".jsonl"),e)
        success+=e["success"]
        steps+=e["steps"]*e["success"]
        families[e["family"]]+=e["success"]
        stops[e["status"]]+=1
    record=dict(tag=tag,success=success,win_steps=steps,families=families,stops=stops)
    append(out/"scores.jsonl",record)
    return record


def prepared(mode,out):
    model=release(mode)
    best=None
    for t in (.20,.60,1.00):
        model.threshold.fill_(t)
        score=evaluate(model,out,f"gate-{round(t*100):03}")
        candidate=(score["success"],-score["win_steps"],t)
        if best is None or candidate>best:
            best=candidate
            torch.save(model.state_dict(),out/"selected.pt")
            save(out/"selection.json",dict(threshold=t,success=score["success"],sha=sha(out/"selected.pt")))


def load_selected(mode):
    folder=RUN/("LR04-"+mode)
    path=folder/"selected.pt"
    if sha(path)!=json.loads((folder/"selection.json").read_bytes())["sha"]:
        raise ValueError("warm weights changed")
    model=release(mode)
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return model


def train(tag,mode,out):
    pilot=tag=="LR05p"
    model=load_selected(mode)
    control=load_selected(mode)
    model.physical.cuda()
    opt=torch.optim.Adam(model.physical.parameters(),lr=.001)
    rng=np.random.default_rng(89008)
    bank=read(admitted(BANK))
    pool=[i for items in split()["rl"].values() for i in items]
    order=np.random.default_rng(89006).permutation(pool)[:512]
    start=1
    if not pilot:
        previous=RUN/f"LR05p-{mode}"
        state=torch.load(previous/"resume.pt",map_location="cuda",weights_only=True)
        model.physical.load_state_dict(state["head"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state=state["rng"]
        start=state["update"]+1
    for u in range(start,5 if pilot else 33):
        before=perf_counter()
        opt.zero_grad()
        old=[p.detach().clone() for p in model.physical.parameters()]
        examples=[]
        for i in order[(u-1)*16:u*16]:
            row=bank[i]
            ref,_=ride(control,row)
            e,data=ride(model,row,rng)
            adv=e["reward"]-ref["reward"]
            append(out/"episodes.jsonl",dict(update=u,i=int(i),control=ref,sampled=e,advantage=adv))
            if not data:
                continue
            x,p,a=(torch.as_tensor(np.asarray(v),device="cuda") for v in zip(*data))
            lp=model(x,p).log_softmax(-1)
            (-adv/128*lp.gather(1,a[:,None]).sum()).backward()
            examples.append((x[:16],p[:16],lp[:16].detach().exp()))
        norm=float(torch.nn.utils.clip_grad_norm_(model.physical.parameters(),1))
        opt.step()
        with torch.no_grad():
            shift=max(float((p-q).abs().max()) for p,q in zip(model.physical.parameters(),old))
            dp=max((float((model(x,p).softmax(-1)-orig).abs().max()) for x,p,orig in examples),default=0.)
        peak=torch.cuda.max_memory_reserved()
        append(out/"updates.jsonl",dict(update=u,grad=norm,weights=shift,physical=dp,peak=peak,
                                       device=torch.cuda.get_device_name(),seconds=perf_counter()-before))
        if peak>.30*1024**3 or not np.isfinite(norm+dp):
            raise ValueError("invalid pilot or exhausted memory budget")
        if u in (8,16,32):
            torch.save(model.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and min(norm,dp,shift)>0:
            break
        if pilot and u==4:
            save(out/"closed.json",dict(reason="no positive physical change"))
            return
    torch.save(dict(update=u,head=model.physical.state_dict(),optimizer=opt.state_dict(),
                    rng=rng.bit_generator.state),out/"resume.pt")


def after(mode,out):
    best=None
    for u in (8,16,32):
        model=load_selected(mode)
        path=RUN/f"LR05t-{mode}/rl-{u:02}.pt"
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        score=evaluate(model,out,f"rl-{u:02}")
        order=score["success"],-score["win_steps"],-u
        if best is None or order>best:
            best=order
            (out/"frozen.pt").write_bytes(path.read_bytes())
            save(out/"selection.json",dict(update=u,success=score["success"],sha=sha(path)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("LR00","LR04","LR05p","LR05t","LR06"))
    parser.add_argument("--mode",choices=("W","L"))
    args=parser.parse_args()
    if bool(args.mode)!=(args.tag!="LR00"):
        parser.error("specify an arm for every stage except LR00")
    torch.set_num_threads(1)
    out=output(args.tag+("-"+args.mode if args.mode else ""))
    try:
        if args.tag=="LR00":
            model=build()
            torch.save(model.state_dict(),out/"initial.pt")
            evaluate(model,out,"original")
        elif args.tag=="LR04":
            prepared(args.mode,out)
        elif args.tag=="LR06":
            after(args.mode,out)
        else:
            train(args.tag,args.mode,out)
    except Exception as exc:
        save(out/"failure.json",dict(error=repr(exc)))
        raise
