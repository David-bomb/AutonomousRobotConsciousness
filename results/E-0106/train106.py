"""Two independent deterministic family-fixed repeats, anchored to E-0102 scratch B12."""
import argparse
from datetime import datetime, timezone
import json
import msvcrt
import os
import random
import sys
import time

from generations import Store, bind, parts, read, require, put, pack
from runtime106 import (ROOT, MAN, MARK, ARCHIVE, SEED, E, digest, strict,
    profile, require_strict, load_original, freeze_queue, thaw_queue, plan)

BUDGETS=MAN["protocol"]["budgets"]
TRAIN=ROOT/"registration.json"
CONSUMED=(393216,721039)
GROUPS=(2660,4641)
CODE=("generations.py","test_generations.py","runtime106.py","train106.py")


def registration(torch):
    code={n:digest(ROOT/n) for n in CODE}
    checks=ROOT/"checks"/("ok-"+code["generations.py"][:12]+".json")
    proof=read(checks)
    require(proof["success"] and all(code[k]==v for k,v in proof["code"].items()),"Run recovery tests")
    for run in MAN["runs"].values():
        for b in run["closed"]:
            cfg=b["config"]["config"].copy()
            cfg.pop("replicate",None)
            require(plan(b["threshold"])==cfg,"Historical plan mismatch")
    device=profile(torch)
    require(device==read(E/"registration.json")["device"],"CUDA environment changed")
    return dict(experiment="E-0106", replicas=["A","B"], seed=SEED, initial=MAN["donor"],
        manifest=MARK, archive=ARCHIVE, local_code=code, checks=digest(checks), device=device,
        protocol=MAN["protocol"], sources=MAN["registered_sources"], control="B restart in separate process after group 16",
        mode="strict from B12, fresh Adam, never import legacy optimizer or another replica",
        objective="original GRPO; G4 one start/update batch, temperature .25, lr .0001, minibatch 48, 2 epochs",
        reward="E-0102 feasible log-linear-exp, no edits",
        training=["train-pools.json","family-frontier/train.json"], expected_prefixes=[MAN["runs"][k]["used"] for k in MAN["runs"]],
        compare="same registered budgets. Also mark exact group cutoffs. No selection by dev.",
        stop="First closed registered threshold >=720896 covering >=721039 commands and >=4641 groups. Up to registered 1048576. Extend only to cover both. Freeze nominal 393216 and 720896 for primary data effect.",
        measurements="Only archived train and dev E-0018; dev read after training in a separate process, no feedback.",
        checkpoints="first group, every >=4096 steps, budget boundaries, group cutoffs and diagnostic group 16",
        acceptance="two complete independent chains must match exact actions, source tasks, tape, tensors, Adam, RNG, queues and counters")


def progress(text,**data):
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),event=text,**data)),flush=True)


def snapshot(torch,net,queue,history,groups):
    import numpy as np
    n=np.random.get_state()
    return dict(net=net.net.state_dict(),adam=net.optim.state_dict(),history=history,
        rng=dict(python=random.getstate(),shuffle=net.rng.getstate(),cpu=torch.get_rng_state(),
                 gpu=torch.cuda.get_rng_state(),numpy=(n[0],n[1].tolist(),*n[2:])),
        queue=freeze_queue(queue),counters=dict(groups=groups,commands=net.commands,updates=net.updates))


def install(torch,engine,state):
    import numpy as np
    q=thaw_queue(engine.schedule,engine.pools,state["queue"])
    # Only the validated generation reaches this local, initially unused learner.
    net=engine.measure.initialize("grpo",SEED)
    net.net.load_state_dict(state["net"])
    net.optim.load_state_dict(state["adam"])
    net.commands=state["counters"]["commands"]
    net.updates=state["counters"]["updates"]
    rng=state["rng"]
    random.setstate(rng["python"])
    net.rng.setstate(rng["shuffle"])
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["gpu"])
    n=rng["numpy"]
    np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),*n[2:]))
    require(parts(snapshot(torch,net,q,state["history"],q.i))==parts(state),"Installed state differs")
    return net,q,state["history"]


def group(engine,learner,s,history):
    task,kind=s.next()
    paths,records=engine.night.collect(learner,engine.rows[task],4)
    rewards=[r["actual_return"] for r in records]
    wins=sum(r["success"] for r in records)
    if wins!=4:
        s.weak.add(task)
    learner.commands+=sum(map(len,paths))
    require(engine.objective.accepted("grpo",records),"Unexpected rejection")
    adv=engine.objective.advantages(rewards,"grpo",task,history)
    stats=engine.objective.fit(learner,paths,adv,"grpo")
    return dict(group=s.i,task=task,kind=kind,wins=wins,varying=min(rewards)!=max(rewards),
                accepted=True,commands=learner.commands,updates=learner.updates,
                mean_loss=sum(a[0] for a in stats)/len(stats),
                clip_fraction=sum(a[1] for a in stats)/len(stats),
                max_grad=max(a[2] for a in stats),rides=records)


def finished(frame):
    return frame.receipt["closed"] and frame.receipt["budget"]>=720896 and (
        (frame.end["commands"]>=CONSUMED[-1] and frame.end["groups"]>=GROUPS[-1])
        or frame.receipt["budget"]==BUDGETS[-1])


def train(label,resume,cut):
    torch=strict()
    engine=load_original()
    reg=registration(torch)
    reg_id=bind(TRAIN,reg)
    parent=ROOT/label
    require(parent.exists()==resume,"Fresh label required unless --resume")
    if not resume:
        parent.mkdir()
    run=dict(branch=label,registration=reg_id,experiment="E-0106")
    if resume:
        require(read(parent/"run.json")==run,"Unbound branch")
    bind(parent/"run.json",run)
    with (parent/"lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        log=Store(parent/"generations",label,reg_id,BUDGETS)
        if resume:
            learner,s,h=log.restore(lambda st:install(torch,engine,st))
            position=log.frames[-1]
            progress("loaded",branch=label,seq=position.receipt["seq"],key=position.key,
                     rejected=log.rejected,**position.end)
            bind(parent/"restarts"/(position.key+".json"),dict(key=position.key,
                 parts=position.receipt["parts"],rejected=log.rejected,**position.end))
        else:
            learner=engine.measure.initialize("grpo",SEED)
            require(not learner.optim.state and learner.commands==learner.updates==0,"Fresh start")
            require(learner.cfg["batch"]==48 and learner.optim.param_groups[0]["lr"]==.0001,"optimizer")
            from block_restore import initial_weights
            require(initial_weights(learner.net.state_dict())==MAN["donor"]["tensors"],"B12 tensors")
            s=engine.schedule(engine.pools,SEED)
            s.begin_block(plan(BUDGETS[0]))
            h={}
            position=log.commit(snapshot(torch,learner,s,h,0),b"",BUDGETS[0])
            progress("fresh",branch=label,pid=os.getpid(),start=position.receipt["parts"])
        if finished(position):
            return
        start=time.monotonic()
        while True:
            budget=log.next_budget(position)
            require(budget is not None,"No registered budget")
            s.begin_block(plan(budget))
            last=learner.commands
            buf=bytearray()
            while learner.commands<budget:
                r=group(engine,learner,s,h)
                buf.extend((json.dumps(r,separators=(",",":"),allow_nan=False)+"\n").encode())
                if (learner.commands-last>=4096 or learner.commands>=budget or s.i in (1,16,*GROUPS)
                    or any(last<n<=learner.commands for n in CONSUMED)):
                    require_strict(torch)
                    require(all(a["exp_avg"].is_cuda and a["exp_avg_sq"].is_cuda
                               for a in learner.optim.state.values()) and len(learner.optim.state)==10,"Adam device")
                    position=log.commit(snapshot(torch,learner,s,h,s.i),bytes(buf),budget)
                    buf.clear()
                    last=learner.commands
                    if s.i in (1,16,*GROUPS) or position.receipt["closed"] or len(log.frames)%8==0:
                        progress("committed",branch=label,budget=budget,seq=position.receipt["seq"],
                            prefix=position.receipt["prefix"],seconds=round(time.monotonic()-start,1),**position.end)
                    if cut and s.i==16:
                        put(parent/"planned.json",pack(dict(key=position.key,parts=position.receipt["parts"],pid=os.getpid())))
                        return
            if finished(position):
                progress("complete",branch=label,key=position.key,**position.end)
                return


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("label",choices=["A","B"])
    options=cli.add_mutually_exclusive_group()
    options.add_argument("--resume",action="store_true")
    options.add_argument("--cut",action="store_true")
    args=cli.parse_args()
    require(not args.cut or args.label=="B","Only B has planned restart")
    train(args.label,args.resume,args.cut)
