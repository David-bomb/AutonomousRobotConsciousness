"""Independent strict CUDA transfers. Only new generation directories can be restored."""
import argparse
import json
import msvcrt
from pathlib import Path
import random
import time
from core108 import (I,F,D,G,N,Q,BR,STEPS,ARMS,DEV,MARK,ARCH,SEED,MAN,engine,read,verify,digest,sha,pack,pinned,check,normalize,
    Store,bind,decode,parts,config,thaw,require_strict,fingerprint)

TR=I/"registration.json"
LABELS=[tag+"-"+arm for tag in BR for arm in ARMS]

def registration():
    hist=read(I/"history.json")
    check(hist["core"]==digest(I/"core108.py") and hist["script"]==digest(I/"history108.py") and hist["manifest"]==MARK,"Gate")
    plans={k+"-"+v:[config(k,v,n) for n in STEPS[k]] for k in BR for v in ARMS}
    return dict(study="E-0108",manifest=MARK,archive=ARCH,history=digest(I/"history.json"),
       files={x:digest(I/x) for x in ("archive108.py","core108.py","history108.py","train108.py")},
       environment=read(pinned(G/"registration.json"))["device"],plans=plans,parents=MAN["parents"],
       initialization="registered measure.initialize('grpo',95002), replace network only, fresh Adam lr .000025 and RNG",
       course="720 candidate tasks, empty targeted set, same legacy rehearsal and weak retry. No additional goals.",
       model="Navigator, G4, 16 starts, original partition + fit_pooled, two epochs. No carry of pending paths across budget.",
       primary=65536,thresholds=STEPS,dev=digest(pinned(DEV)),
       stop="Initial registered bounds only; separate achieved-continuation and onward branches excluded.",
       comparisons="All frozen points on dev E-0018; no selection. Diagnostic comparisons use common group prefixes only.")
def freeze(torch,l,q,h):
    import numpy as np
    n=np.random.get_state()
    return dict(net=l.net.state_dict(),adam=l.optim.state_dict(),history=h,queue=normalize(q),
        rng=dict(python=random.getstate(),shuffle=l.rng.getstate(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),
                 numpy=(n[0],n[1].tolist(),*n[2:])),
        counters=dict(groups=q.i,commands=l.commands,updates=l.updates))

def init(e,tag,arm):
    l=e.init("grpo",SEED)
    item=MAN["parents"][tag][arm]
    weights=pinned(D/item["path"])
    check(digest(weights)==item["sha"] and item["budget"]==(8192 if tag=="R28" else 24576),"Donor")
    l.net.load_state_dict(e.torch.load(weights,weights_only=True,map_location="cuda")["state"])
    for group in l.optim.param_groups:group["lr"]=.000025
    check(not l.optim.state and l.commands==l.updates==0 and l.cfg["batch"]==48 and
        fingerprint(dict(l.net.state_dict()))==item["tensors"] and e.temp(l.net,.25) is None,"Initialization")
    return l

def restore(e,l,state):
    import numpy as np
    torch=e.torch
    q=thaw(e,state["queue"])
    l.net.load_state_dict(state["net"])
    l.optim.load_state_dict(state["adam"])
    l.commands=state["counters"]["commands"]
    l.updates=state["counters"]["updates"]
    rng=state["rng"]
    random.setstate(rng["python"])
    l.rng.setstate(rng["shuffle"])
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["gpu"])
    n=rng["numpy"]
    np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),*n[2:]))
    check(parts(freeze(torch,l,q,state["history"]))==parts(state),"Installed mismatched state")
    return q,state["history"]

def train_block(e,l,q,h,b):
    rows=[]
    batch=[]
    adv=[]
    while len(rows)<16 and l.commands<b:
        task,kind=q.next()
        paths,records=e.collect(l,e.rows[task],4)
        wins=sum(r["success"] for r in records)
        rewards=[r["actual_return"] for r in records]
        if wins!=4:q.weak.add(task)
        check(e.obj.accepted("grpo",records) and len(paths)==4,"Unexpected rejection")
        l.commands+=sum(map(len,paths))
        batch.extend(paths)
        adv.extend(e.obj.advantages(rewards,"grpo",task,h))
        rows.append(dict(group=q.i,task=task,kind=kind,wins=wins,varying=min(rewards)!=max(rewards),
             accepted=True,commands=l.commands,updates=l.updates,mean_loss=None,clip_fraction=None,max_grad=0.,rides=records))
    stats=e.fit(l,batch,adv,"grpo")
    check(len(stats)==len(rows)*2 and l.updates==2*q.i,"Optimizer count")
    rows[-1].update(updates=l.updates,mean_loss=sum(x[0] for x in stats)/len(stats),
        clip_fraction=sum(x[1] for x in stats)/len(stats),max_grad=max(x[2] for x in stats),
        fit=dict(groups=len(rows),norms=[x[2] for x in stats],nonzero_advantages=sum(a!=0. for a in adv)))
    return b"".join((json.dumps(x,separators=(",",":"),allow_nan=False)+"\n").encode() for x in rows)

def run(label,resume):
    check(verify()["archive"]==ARCH,"Archive check")
    e=engine(True)
    torch=e.torch
    reg=bind(TR,registration())
    tag,arm=label.split("-")
    path=I/"runs"/label
    check(path.exists()==resume,"Explicit resume only")
    path.mkdir(parents=True,exist_ok=resume)
    bind(path/"run.json",dict(label=label,registration=reg,donor=MAN["parents"][tag][arm]))
    with (path/"lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        log=Store(path/"generations",label,reg,STEPS[tag])
        l=init(e,tag,arm)
        if resume:
            q,h=log.restore(lambda s:restore(e,l,s))
            print("restored",label,log.frames[-1].end,log.rejected,flush=True)
        else:
            q=e.schedule(e.pools,SEED)
            q.begin_block(config(tag,arm,STEPS[tag][0]))
            h={}
            log.commit(freeze(torch,l,q,h),b"",STEPS[tag][0])
        t0=time.monotonic()
        print(label,"start",log.frames[-1].key,flush=True)
        while l.commands<STEPS[tag][-1]:
            b=log.next_budget(log.frames[-1])
            q.begin_block(config(tag,arm,b))
            segment=train_block(e,l,q,h,b)
            require_strict(torch)
            check(len(l.optim.state)==10 and all(v["exp_avg"].is_cuda and v["exp_avg_sq"].is_cuda and
                int(v["step"])==l.updates for v in l.optim.state.values()),"Adam state")
            frame=log.commit(freeze(torch,l,q,h),segment,b)
            if frame.receipt["closed"] or len(log.frames)%16==0:
                print(label,b,frame.end,frame.receipt["parts"]["net"][:12],round(time.monotonic()-t0,1),flush=True)
        check([f.receipt["budget"] for f in log.frames if f.receipt["closed"]]==STEPS[tag],"Skipped budget")
        bind(path/"closed.json",dict(key=log.frames[-1].key,registration=reg,end=log.frames[-1].end))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("label",choices=LABELS)
    cli.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    run(args.label,args.resume)
